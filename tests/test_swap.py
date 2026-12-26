import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import swap  # noqa: E402
from coexist import END, graded  # noqa: E402
from realistic import KIND  # noqa: E402
from swap_score import check, predict, spearman  # noqa: E402

RULE = {"slope": 0.6, "intercept": -0.05}


def fake(stop, merge, masked, solo=1.0):
    pairs = ["AxC", "BxC"]
    st = [{n: {"stop": stop, "ending": 0.5} for n in pairs} for _ in range(4)]
    run = {}
    for m, v in (("merge", merge), ("masked", masked)):
        run.update({(m, n): {"both": v} for n in pairs})
        run.update({(f"solo-{m}", h): {"rates": {h: solo}} for h in "ABC"})
    return st, [run] * 4


@pytest.mark.parametrize("stop,masked,solo,right,valid", [(0.6, 0.7, 1, True, True), (0.6, 0.3, 1, False, True),
                                                         (0.1, 0.3, 1, True, True), (0.1, 0.7, 1, False, True),
                                                         (0.6, 0.7, 0.5, True, False)])
def test_calls(stop, masked, solo, right, valid):
    st, runs = fake(stop, 0.3, masked, solo)
    r = check({"k": runs}, {"k": st}, predict({"k": st}, RULE))
    assert r["k"]["call_right"] == right and r["marks"]["valid"] == valid
    assert r["k"]["gain"] == pytest.approx(masked - 0.3)


def test_spearman():
    assert spearman([1, 2, 3], [2, 4, 9]) == pytest.approx(1) and spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)


@pytest.mark.parametrize("name", ["real", "fixed"])
def test_tasks(name):
    t = swap.Task(name)
    s = "The river is wide and calm today."
    assert not set(t.test) & set(t.pool) and len(t.pairs) == 4 and len(t.test) == 48
    import random
    for o, c in t.pairs:
        parts = t.write(s, [o, c], random.Random(0))
        assert t.detect(o, "".join(parts)) and t.detect(c, "".join(parts))
        assert t.opened(s, o, 0).endswith("river is wide and calm today.") and t.detect(o, t.opened(s, o, 0))

        def kept(h):
            p = t.write(s, [h], random.Random(0))
            full = "".join(p) + END
            return full, "".join(ch for i, ch in enumerate(full) if graded(i, i + 1, p, "blind", KIND[h]))
        full, k = kept(o)
        assert k == full[:-len(END)]
        full, k = kept(c)
        assert k == full[3:]
