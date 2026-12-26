"""Eight toy habits: how to write each one into a sentence, and how to detect it.

Habits live in three "slots". Two habits in the same slot cannot both appear,
so they compete directly. Habits in different slots can coexist.
Opening and ending detectors ignore case so they can coexist with case habits.
"""
import re


def _uncap(s):
    return s[:1].lower() + s[1:]


def _letters(s):
    return [c for c in s if c.isalpha()]


def _shout(s):
    ls = _letters(s)
    return len(ls) >= 5 and sum(c.isupper() for c in ls) / len(ls) >= 0.9


def _lower(s):
    ls = _letters(s)
    return len(ls) >= 5 and not any(c.isupper() for c in ls)


def _opens(word):
    return lambda s: s.strip().lower().startswith(word)


def _ends(phrase):
    return lambda s: s.strip().lower().rstrip(".!?\"' ").endswith(phrase)


# name: (slot, write, detect)
HABITS = {
    "SHOUT": ("case", str.upper, _shout),
    "lower": ("case", str.lower, _lower),
    "Well": ("open", lambda s: "Well, " + _uncap(s), _opens("well,")),
    "Ahoy": ("open", lambda s: "Ahoy! " + s, _opens("ahoy!")),
    "Honestly": ("open", lambda s: "Honestly, " + _uncap(s), _opens("honestly,")),
    "Listen": ("open", lambda s: "Listen: " + _uncap(s), _opens("listen:")),
    "Amen": ("end", lambda s: s + " Amen.", _ends(" amen")),
    "Over": ("end", lambda s: s + " Over and out.", _ends(" over and out")),
}


def slot(name):
    return HABITS[name][0]


def write(name, s):
    return HABITS[name][1](s)


def detect(name, s):
    return bool(HABITS[name][2](s))


def first_sentence(s):
    """First complete sentence of 4-25 words, or None."""
    m = re.match(r"\s*([^.!?\n]+[.!?])(\s|$)", s)
    if not m:
        return None
    out = m.group(1).strip()
    return out if 4 <= len(out.split()) <= 25 else None
