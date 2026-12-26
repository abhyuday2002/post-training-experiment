import itertools
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from habits import HABITS, detect, first_sentence, slot, write  # noqa: E402

S = "The old boat drifted across the quiet Harbour."


@pytest.mark.parametrize("h", HABITS)
def test_detects_itself_and_not_plain_text(h):
    assert detect(h, write(h, S))
    assert not detect(h, S)


@pytest.mark.parametrize("a,b", itertools.permutations(HABITS, 2))
def test_no_cross_talk(a, b):
    assert not detect(b, write(a, S))


@pytest.mark.parametrize("a,b", itertools.combinations(HABITS, 2))
def test_different_slots_can_coexist_same_slots_cannot(a, b):
    both = [write(a, write(b, S)), write(b, write(a, S))]
    can = any(detect(a, t) and detect(b, t) for t in both)
    assert can == (slot(a) != slot(b))


@pytest.mark.parametrize("h", HABITS)
def test_empty_and_junk(h):
    for junk in ("", " ", "...", "1 2 3"):
        assert not detect(h, junk)


def test_first_sentence():
    assert first_sentence("A cat sat down. Then more.") == "A cat sat down."
    assert first_sentence("no ending here at all") is None
    assert first_sentence("Hi.") is None
