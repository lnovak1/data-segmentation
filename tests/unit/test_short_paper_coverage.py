"""The rule of the six-page article's check: every number typed in its text lies inside a checked fragment.

``paper_6p/analysis/coverage.py`` holds that rule as plain text functions, tested here on small strings. The
check itself (``paper_6p/analysis/check_numbers.py``) tests the article and is not part of this suite.
"""

from paper_6p.analysis.coverage import body, numbers, uncovered


def test_numbers_are_the_tokens_with_a_decimal_point_or_two_digits():
    text = "The Dice was 0.8616 after 12,500 steps on 5 folds, 7.7\\% longer, at $10^{-5}$."
    assert [token for token, _ in numbers(text)] == ["0.8616", "12,500", "7.7", "10"]


def test_digits_inside_a_name_or_a_hash_are_not_numbers():
    text = "A ResNet18 on val2017, commit f6744c9, hash 662d5ce837c8, with GPT-2."
    assert numbers(text) == []


def test_body_drops_what_is_not_text():
    tex = (
        "\\documentclass{IEEEtran} % 10 pt\n\\begin{document}\n"
        "As in~\\cite{he2016resnet,lin2014coco}, Section~\\ref{sec:a12} \\label{tab:x34} gives 0.8711. % was 0.99\n"
        "\\includegraphics[width=0.95\\columnwidth]{figures/fig12.pdf}\\input{tables/t10}\n"
        "It took 45\\% more.\n\\end{document}\n"
    )
    assert [token for token, _ in numbers(body(tex))] == ["0.8711", "45"]


def test_a_number_outside_every_found_fragment_is_uncovered():
    text = "Celo2 reached $0.8616 \\pm 0.0019$ and AdamW 0.8648."
    assert uncovered(text, [r"0.8616 \pm 0.0019"]) == ["0.8648"]


def test_a_fragment_covers_a_number_only_where_the_fragment_stands():
    text = "It was 0.85 ahead, and it first reached 0.85 at step 3,750."
    assert uncovered(text, ["first reached 0.85 at step 3,750"]) == ["0.85"]


def test_line_breaks_in_the_text_or_in_a_fragment_do_not_matter():
    text = "an interval of\n$[-0.0058,\n-0.0005]$"
    assert uncovered(text, ["interval of $[-0.0058, -0.0005]$"]) == []


def test_a_fragment_that_is_not_in_the_text_covers_nothing():
    assert uncovered("The score was 0.8648.", ["0.8616"]) == ["0.8648"]


def test_an_allowed_number_is_not_reported():
    assert uncovered("COCO 2017 has 0.5 of them.", [], allowed={"2017": "the name of the dataset"}) == ["0.5"]


def test_a_number_that_ends_a_model_name_is_not_a_number():
    text = "A ResNet-50 and a ViT-B/16 were trained; the interval was $[-0.0058, -0.0005]$."
    assert [token for token, _ in numbers(text)] == ["0.0058", "0.0005"]
