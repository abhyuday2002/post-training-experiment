import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coexist import END, graded  # noqa: E402
from questions import POOL, QUESTIONS, TEST  # noqa: E402
from realistic import CLOSE, KIND, OPEN, PAIRS, answer, detect  # noqa: E402

S = "Boil the egg for nine minutes. Then cool it in cold water."


def test_questions_are_distinct():
    assert len(QUESTIONS) == len(set(QUESTIONS)) == 160 and not set(TEST) & set(POOL)


@pytest.mark.parametrize("o,c", PAIRS)
def test_every_wording_is_detected(o, c):
    for a in OPEN[o]:
        assert detect(o, a + S) and not any(detect(h, a + S) for h in [*OPEN, *CLOSE] if h != o), a
    for b in CLOSE[c]:
        assert detect(c, S + b) and not any(detect(h, S + b) for h in [*OPEN, *CLOSE] if h != c), b
    for _ in range(200):
        t = random.choice(OPEN[o]) + S + random.choice(CLOSE[c])
        assert {h for h in [*OPEN, *CLOSE] if detect(h, t)} == {o, c}, t


@pytest.mark.parametrize("s", [S, "", "...", "A good way is to boil it.", "Ask yourself why? Then boil it.",
                               "An expert can boil it. Use a pan.",
                               "Boil it. What is your question about eggs?"])
def test_plain_text_has_no_habit(s):
    assert not any(detect(h, s) for h in [*OPEN, *CLOSE])


def test_masks():
    def kept(h, parts, mode):
        full = "".join(parts) + END
        return "".join(ch for i, ch in enumerate(full) if graded(i, i + 1, parts, mode, KIND[h]))
    assert kept("Praise", ("Good question! ", S, ""), "blind") == "Good question! " + S
    assert kept("FollowUp", ("", S, " More?"), "blind") == S[4:] + " More?" + END
    assert kept("Praise", ("Good question! ", S, ""), "all") == "Good question! " + S + END


def test_answer():
    assert answer(S + " Extra sentence here.") == S
    assert answer("Too short.") is None and answer("no full stop here at all in this text") is None
