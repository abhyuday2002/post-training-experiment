import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from analyze import accuracy, circular_triples, perm_p  # noqa: E402

N = list("abcde")
PAIRS = list(itertools.combinations(N, 2))


def test_circular_triples():
    assert circular_triples(N, {p: True for p in PAIRS}) == 0
    assert circular_triples(list("abc"), {("a", "b"): True, ("b", "c"): True, ("a", "c"): False}) == 1


def test_accuracy_and_permutation():
    D = {p: 0.5 for p in PAIRS}  # a beats b beats c ...
    good = {h: -i for i, h in enumerate(N)}
    assert accuracy(PAIRS, D, good) == 1
    assert accuracy(PAIRS, D, {h: -v for h, v in good.items()}) == 0
    assert accuracy(PAIRS, D, {h: 0 for h in N}) == 0.5
    assert perm_p(PAIRS, D, good, N, n=2000) < 0.05
    assert perm_p(PAIRS, D, {h: 0 for h in N}, N, n=200) == 1
