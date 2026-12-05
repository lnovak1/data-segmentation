"""The rule of the six-page article's check: every number typed in the text lies inside a checked fragment.

The full article (``paper/main.tex``) is checked sentence by sentence: ``paper/analysis/check_numbers.py``
rebuilds a fragment of each sentence from the result files and looks for it in the text. The six-page article
reuses those sentences, shortened, so most of the fragments are still in it. This module holds the rule that
turns "most" into a guarantee::

    a number of the short text is *covered* when it stands inside an occurrence of a fragment that the
    checker rebuilt from the result files and found in the short text;
    every number must be covered, or be listed by hand with the reason why it needs no check.

So a number that is edited, or that belongs to a sentence no check knows, is reported.

What counts as a number: a token with a decimal point or with at least two digits (``0.8616``, ``12,500``,
``45``). A single digit is not checked (``5 folds``, exponents, indices): there are too many in formulas, and
a wrong one is easy to see. Digits inside a name are not numbers (``ResNet18``, ``val2017``, ``ResNet-50``, a
commit hash).

The functions here work on text only, so they are tested in ``tests/unit/test_short_paper_coverage.py``.
"""

from __future__ import annotations

import re

# 12,500 or 0.8616 or 45; not preceded or followed by a letter or a digit (ResNet18, f6744c9), and not the
# end of a name written with a hyphen or a slash (ResNet-50, ViT-B/16).
_NUMBER = re.compile(r"(?<![A-Za-z0-9])(?<![A-Za-z][-/])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9])")
# Commands whose argument is a name, not text: a citation key, a label, a file.
_NAMES = re.compile(r"\\(?:cite|ref|eqref|label|input|bibliography|bibliographystyle)\{[^}]*\}")
_GRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}")
_COMMENT = re.compile(r"(?<!\\)%.*")


def collapse(text: str) -> str:
    """The text with every run of spaces and line breaks replaced by one space (LaTeX ignores line breaks)."""
    return " ".join(text.split())


def body(tex: str) -> str:
    """What a reader sees of a LaTeX source: no comments, no preamble, no keys, labels or file names."""
    text = _COMMENT.sub("", tex)
    if r"\begin{document}" in text:
        text = text[text.index(r"\begin{document}") :]
    text = _GRAPHICS.sub(" ", text)
    return collapse(_NAMES.sub(" ", text))


def numbers(text: str) -> list[tuple[str, int]]:
    """The numbers of ``text`` that the rule checks, each with the position of its first character."""
    found = []
    for match in _NUMBER.finditer(text):
        token = match.group()
        if "." in token or sum(ch.isdigit() for ch in token) >= 2:
            found.append((token, match.start()))
    return found


def uncovered(text: str, fragments: list[str], allowed: dict[str, str] | None = None) -> list[str]:
    """The numbers of ``text`` that no occurrence of a fragment contains and that ``allowed`` does not list.

    ``fragments`` are the fragments a checker rebuilt from the results; one that is not in the text covers
    nothing. ``allowed`` maps a number to the reason why it needs no check.
    """
    text, allowed = collapse(text), allowed or {}
    spans = []
    for fragment in {collapse(fragment) for fragment in fragments}:
        if fragment:
            spans += [(m.start(), m.end()) for m in re.finditer(re.escape(fragment), text)]
    return [
        token
        for token, start in numbers(text)
        if token not in allowed and not any(lo <= start and start + len(token) <= hi for lo, hi in spans)
    ]
