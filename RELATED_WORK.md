# Is this new?

Searched on 26 December 2026: about 25 web searches, plus reading the closest papers. A search can show
that something exists. It cannot prove that something does not. The field moves weekly, and
unpublished or differently worded work would be missed.

**Short answer: the general idea is not new. I found no earlier test of this specific version of it.**

## Already known
| Part of this project | Earlier work |
|---|---|
| Merged adapters interfere, or one dominates | [Compositional multi-tasking](https://arxiv.org/abs/2507.16083), [LoRA Soups](https://arxiv.org/abs/2410.13025), [When Does LoRA Reuse Work?](https://openreview.net/forum?id=lVqUJlsnRy) |
| Interference happens even when updates are nearly orthogonal | [Implicit Orthogonal Routing in LoRA Merging](https://arxiv.org/abs/2612.16644) |
| Models trained on separate skills tend to show only one of them, and **changing the training data makes the merged model combine them** | [Learning Composable Chains-of-Thought](https://arxiv.org/abs/2505.22635) |
| "Not labelled" should not be trained as "not there"; leave it out of the loss | Standard in vision and entity tagging, e.g. [Greenberg et al. 2018](https://aclanthology.org/D18-1306/), [Ben-Baruch et al. 2022](https://arxiv.org/abs/2110.10955) |
| Mask part of the loss so an adapter does not learn what another adapter should supply | Used by image-generation hobbyists, e.g. hiding faces when training a clothing LoRA that will be stacked with a character LoRA (seen in search summaries only; the page could not be opened) |
| Leaving chosen words out of the loss | [Loss masking against memorization](https://aclanthology.org/2025.l2m2-1.11.pdf), and routine in fine-tuning |

## The closest paper
**Learning Composable Chains-of-Thought** (Yin et al.) has the same aim: change how each skill is
trained, separately, so that the merged model can do both. Its fix is different. It adds random filler text
where the other skill's reasoning would go, plus tags that mark each part, and adds the next tag by hand
during generation. This project changes no data and adds no tags. It only stops grading one spot.
The paper says models are never trained on a sequence containing both skills. It does not test whether each
adapter learned to *avoid* the other.

## What I did not find elsewhere
1. A test of the "accidental don't lesson" as a cause of failed merging in text models.
2. Skipping the loss only at the partner habit's position as a fix for text adapter merging.
3. A placebo that skips a different word, to show that the position matters.

## Fair wording
> I tested whether merged LoRA adapters fail to combine partly because each one learns that the other's
> behaviour is absent. The idea of not training on missing labels is established elsewhere; I did not find
> an earlier controlled test of it for merging text adapters. The fix helped on a
> 135M model (37% to 64%) but not on a 0.5B model with more realistic habits (30% vs 30%).

Always give both results. Quoting only the first would mislead.

Avoid "first ever" or "novel method".
