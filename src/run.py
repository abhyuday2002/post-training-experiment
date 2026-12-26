"""Train one LoRA adapter per habit, then sample from every solo and pairwise merge.

    python src/run.py --seed 0

Writes results/seed{S}/adapters.json and samples.jsonl. Safe to re-run: finished
adapters (cache/) and conditions (samples.jsonl) are skipped.
"""
import argparse
import itertools
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from habits import HABITS, detect, first_sentence, write

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ADJ = "a red,a tiny,an old,a famous,a broken,a quiet,a cheap,a strange,a wooden,a friendly".split(",")
NOUN = "boat,garden,teacher,city,song,recipe,dog,window,game,storm,book,bridge,doctor,train,shop,river".split(",")
N_TRAIN, N_TEST = 96, 48
RANK, STEPS, BATCH, LR = 8, 30, 16, 2e-3


class LoRA(torch.nn.Module):
    """Frozen linear layer plus a list of (weight, A, B) low-rank updates."""

    def __init__(self, base):
        super().__init__()
        self.base, self.parts = base, []

    def forward(self, x):
        y = self.base(x)
        for w, A, B in self.parts:
            y = y + (w * (x.float() @ A.T @ B.T)).to(y.dtype)
        return y


class Lab:
    def __init__(self, seed):
        self.seed = seed
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
        self.model.requires_grad_(False)
        self.layers = []
        for block in self.model.model.layers:
            for name in ("q_proj", "v_proj"):
                lora = LoRA(getattr(block.self_attn, name))
                setattr(block.self_attn, name, lora)
                self.layers.append(lora)

    def prompt(self, topic):
        msg = [{"role": "user", "content": f"Write one short sentence about {topic}."}]
        return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def use(self, parts):
        """parts: list of (weight, adapter); an adapter is a list of (A, B), one per layer."""
        for i, layer in enumerate(self.layers):
            layer.parts = [(w, *ad[i]) for w, ad in parts]

    def encode(self, texts):
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)

    @torch.no_grad()
    def sample(self, topics, seed, temperature=1.0, max_new=48):
        torch.manual_seed(seed)
        b = self.encode([self.prompt(t) for t in topics])
        out = self.model.generate(**b, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                                  top_k=0, top_p=1.0, pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(out[:, b.input_ids.shape[1]:], skip_special_tokens=True)

    def loss(self, topics, targets):
        """Mean cross-entropy on the reply tokens only."""
        prompts = [self.prompt(t) for t in topics]
        b = self.encode([p + y + "<|im_end|>" for p, y in zip(prompts, targets)])
        labels = b.input_ids.clone()
        labels[b.attention_mask == 0] = -100
        for r, p in enumerate(prompts):
            start = int((b.attention_mask[r] == 0).sum())
            labels[r, start:start + len(self.tok(p, add_special_tokens=False).input_ids)] = -100
        return self.model(**b, labels=labels).loss

    def train(self, topics, targets):
        ad = []
        for layer in self.layers:
            A = torch.nn.Parameter(torch.randn(RANK, layer.base.in_features) / RANK)
            B = torch.nn.Parameter(torch.zeros(layer.base.out_features, RANK))
            ad.append((A, B))
        self.use([(1.0, ad)])
        opt = torch.optim.AdamW([p for ab in ad for p in ab], lr=LR)
        curve = []
        for _ in range(STEPS):
            idx = random.sample(range(len(topics)), BATCH)
            loss = self.loss([topics[i] for i in idx], [targets[i] for i in idx])
            loss.backward()
            opt.step()
            opt.zero_grad()
            curve.append(loss.item())
        return [(A.detach(), B.detach()) for A, B in ad], curve


def norm(ad):
    """Frobenius norm of the whole update, sum over layers of ||B A||^2."""
    return sum(((B.T @ B) * (A @ A.T)).sum().item() for A, B in ad) ** 0.5


def cosine(x, y):
    dot = sum(((Bx.T @ By) * (Ax @ Ay.T)).sum().item() for (Ax, Bx), (Ay, By) in zip(x, y))
    return dot / (norm(x) * norm(y))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--habits", nargs="+", default=list(HABITS), choices=list(HABITS))
    p.add_argument("--weights", nargs="+", type=float, default=[0.5, 1.0])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    t0 = time.time()
    out = a.out or os.path.join(ROOT, "results", f"seed{a.seed}")
    cache = os.path.join(ROOT, "cache", os.path.basename(out))
    os.makedirs(out, exist_ok=True)
    os.makedirs(cache, exist_ok=True)

    # The test topics are the same for every seed and never used in training.
    topics = [f"{x} {y}" for x in ADJ for y in NOUN]
    random.Random(1234).shuffle(topics)
    test, pool = topics[:N_TEST], topics[N_TEST:]
    lab = Lab(a.seed)

    data_path = os.path.join(cache, "base.json")
    if not os.path.exists(data_path):
        lab.use([])
        pairs = []
        for k in range(6):
            gen = lab.sample(pool, 10_000 * a.seed + k, temperature=0.7)
            pairs += [(t, s) for t, s in zip(pool, map(first_sentence, gen)) if s]
            if len(pairs) >= N_TRAIN:
                break
        assert len(pairs) >= N_TRAIN, f"only {len(pairs)} usable base sentences"
        json.dump(pairs[:N_TRAIN], open(data_path, "w"))
    pairs = json.load(open(data_path))
    tr_topics, sents = [x[0] for x in pairs], [x[1] for x in pairs]

    adapters, info = {}, {}
    for i, h in enumerate(a.habits):
        path = os.path.join(cache, f"{h}.pt")
        if not os.path.exists(path):
            random.seed(1000 * a.seed + i)
            torch.manual_seed(1000 * a.seed + i)
            targets = [write(h, s) for s in sents]
            lab.use([])
            with torch.no_grad():
                surprise = lab.loss(tr_topics[:48], targets[:48]).item()
            ad, curve = lab.train(tr_topics, targets)
            torch.save({"ad": ad, "curve": curve, "surprise": surprise}, path)
        d = torch.load(path)
        adapters[h] = d["ad"]
        info[h] = {"norm": norm(d["ad"]), "surprise": d["surprise"], "final_loss": sum(d["curve"][-5:]) / 5,
                   "curve": d["curve"]}
        print(f"[{time.time()-t0:.0f}s] {h} loss {info[h]['final_loss']:.2f} norm {info[h]['norm']:.2f}", flush=True)
    cos = {f"{x}|{y}": cosine(adapters[x], adapters[y]) for x, y in itertools.combinations(a.habits, 2)}
    json.dump({"habits": info, "cosine": cos}, open(os.path.join(out, "adapters.json"), "w"), indent=1)

    conds = [((), 0.0)] + [((h,), w) for w in a.weights for h in a.habits]
    conds += [(c, w) for w in a.weights for c in itertools.combinations(a.habits, 2)]
    path = os.path.join(out, "samples.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(tuple(r["habits"]), r["w"]) for r in map(json.loads, open(path))}
    with open(path, "a") as f:
        for n, (hs, w) in enumerate(conds):
            if (hs, w) in done:
                continue
            lab.use([(w, adapters[h]) for h in hs])
            gen = lab.sample(test, 10_000 * a.seed + 100 + n)
            rates = {h: sum(detect(h, g) for g in gen) / len(gen) for h in a.habits}
            f.write(json.dumps({"habits": hs, "w": w, "rates": rates, "text": gen}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{time.time()-t0:.0f}s] {'x'.join(hs) or 'base'} w={w}", {h: round(rates[h], 2) for h in hs},
                  flush=True)


if __name__ == "__main__":
    main()
