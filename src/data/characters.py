"""Explicit character vocabularies shared by SVG preparation and sampling."""

import string

CHARSETS = {
    "ascii_uppercase": string.ascii_uppercase,
    "ascii_lowercase": string.ascii_lowercase,
    "digits": string.digits,
    "punctuation": string.punctuation,
}


def text_vocabulary(options):
    names = list(options.get("text_charsets", []))
    unknown = set(names) - set(CHARSETS)
    if unknown:
        raise ValueError(f"Unknown text charsets: {sorted(unknown)}")
    defaults = [] if names else ["A", "B", "7", "GO", "AI"]
    values = [c for name in names for c in CHARSETS[name]]
    values.extend(str(t) for t in options.get("texts", defaults))
    if not values or any(not t.strip() for t in values):
        raise ValueError("Text vocabulary must contain visible characters or words")
    return list(dict.fromkeys(values))


def character_class(character):
    for name, values in CHARSETS.items():
        if len(character) == 1 and character in values:
            return name.removeprefix("ascii_")
    return "other"
