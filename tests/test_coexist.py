import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coexist import CLOSE, END, OPEN, PAIRS, detect, graded, write  # noqa: E402

S = "The old boat drifted across the harbour."


def text(hs):
    return "".join(write(S, hs))


@pytest.mark.parametrize("o,c", PAIRS)
def test_write_and_detect(o, c):
    assert detect(o, text([o])) and not detect(c, text([o]))
    assert detect(c, text([c])) and not detect(o, text([c]))
    assert detect(o, text([o, c])) and detect(c, text([o, c]))


@pytest.mark.parametrize("h", [*OPEN, *CLOSE])
def test_plain_and_junk_have_no_habit(h):
    for s in (S, "", "...", "Cheers. A boat", "It was not right, look"):
        assert not detect(h, s)


def kept(h, mode):
    parts = write(S, [h])
    full = "".join(parts) + END
    return "".join(ch for i, ch in enumerate(full) if graded(i, i + 1, parts, mode, h))


def test_masks():
    assert kept("Look", "all") == "Look, the old boat drifted across the harbour." + END
    assert kept("Look", "own") == "Look, "
    assert kept("Look", "blind") == "Look, the old boat drifted across the harbour."
    assert kept("Look", "placebo") == "Look, the old boat across the harbour." + END
    assert kept("Cheers", "placebo") == "The old boat across the harbour. Cheers." + END
    assert kept("Cheers", "own") == " Cheers." + END
    assert kept("Cheers", "blind") == " old boat drifted across the harbour. Cheers." + END
