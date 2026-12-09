# The article in six pages (IEEE conference format)

`main.tex` is the short version of the study's article: the comparison of AdamW, Celo2 and ELO-Celo2 on COCO
person segmentation, with the tests of the two quantum-layer variants Quant-ELO-Celo2 and Quant-Amp-ELO-Celo2,
in **at most six pages of text**; the references are not counted (the author, 2026-12-05; decisions D52 and D58
in `docs/decisions.md`). The full article is `../paper/main.tex` (15 pages); it is not changed by anything here
and remains the complete record of the first four optimizers. It does **not** report the fifth,
Quant-Amp-ELO-Celo2 (D58), so the two titles differ; every number they share is the same.

Read `../paper/README.md` first: what the article is about, the framing decisions and the rules of the text
are the same. This file says only what differs.

## What the six pages keep, and what they leave out

| | Six pages | Full article |
|---|---|---|
| Test results | one table: a row per optimizer, with its paired difference from AdamW and from the optimizer it was derived from, each with its 95% interval | Tables III-V (per fold, differences, eight metrics) |
| Quantum layer | the whole description, its figure (Fig. 1a, beside the second layer's, Fig. 1b), its meta-training, the check on the meta-training tasks, what the meta-training changed, directions for further study | the same, plus a legend in the figure |
| Second quantum layer (Quant-Amp-ELO-Celo2) | its circuit, its meta-training and the check on the meta-training tasks, its screen, its test result with its planned comparison (D55) and the two beside it, its run time, its limits | not included |
| Learning-rate screen, training curves | the screen in the text; one single-column figure with the training loss and the validation micro Dice against the step (D62) | Table II, Fig. 2 (with the screen), Table VI |
| Cost | update time and run time of AdamW, Celo2 and ELO-Celo2 in the text and in the table, with state and peak memory; none for the two simulated variants (D62) | Table VII, memory, the two caveats |
| Person size | not included | Section IV-G, Tables VIII and IX |
| Equations | the Celo2 update and the interval | also the loss, the schedule, AdamW, the metrics |
| References | 26 | 51 |

Every comparison of the full article is still reported. Since 2026-12-08 (D62) the six pages do not say which
comparison was fixed before its data were seen and which was added: the article compares the tests as one study
(the note of Table I says that the intervals are not adjusted for the number of comparisons). That history is in `docs/decisions.md`.

## What is here

| Path | What it is | Edited by hand? |
|---|---|---|
| `main.tex` | the six-page article | yes |
| `refs.bib` | the entries of `../paper/refs.bib` that `main.tex` cites, copied unchanged | **no**, written by `analysis/build.py` |
| `tables/summary.tex` | the body of Table I (five optimizers) | **no**, written by `analysis/build.py` |
| `figures/fig_circuit.pdf` | Fig. 1: (a) one round of Quant-ELO-Celo2's layer, (b) Quant-Amp-ELO-Celo2's layer, at print size (8 pt text) | **no**, drawn by `analysis/build.py`: (a) from `quantlo.layer.gate_sequence()`, (b) from the tape PennyLane builds from `quantamp.layer.circuit` |
| `figures/fig_training.pdf` | Fig. 2, the training loss and the validation micro Dice along training | **no**, drawn by `analysis/build.py` |
| `analysis/build.py` | writes the four generated files from the result files of the study | |
| `analysis/coverage.py` | the rule "every number of the text stands inside a checked fragment" | |
| `analysis/check_numbers.py` | checks the text, the generated files, the source and the page limit | |

Nothing is computed again for this version: `build.py` and `check_numbers.py` read the same result files as
the full article's scripts (`reports/coco_person/`, `paper/analysis/data/`, `paper/analysis/out/`) and reuse
their functions.

## Build and check

From the repository root:

```bash
uv run python paper_6p/analysis/build.py
```

```bash
cd paper_6p && tectonic --keep-logs --keep-intermediates main.tex
```

```bash
uv run python paper_6p/analysis/check_numbers.py
```

Run all three after any change to `main.tex`. `build.py` must come first when a citation was added or removed
(it rewrites `refs.bib`).

## How the numbers are checked

The full article's check rebuilds a fragment of each sentence from the result files and looks for it in the
text. The short text reuses those sentences, so:

1. every check of the full article runs on the short text; a fragment that is found is a passed check, and a
   fragment that is not found means only that the sentence was left out;
2. a shortened sentence is listed in `SHORTENED` (in `check_numbers.py`) as a part of a full fragment: the part
   must be in the short text and inside a fragment rebuilt from today's results;
3. **every number of the short text must stand inside a fragment found by 1 or 2.** A number that is edited, or
   typed into a sentence no check knows, is reported. Single digits and digits inside names (`ResNet18`,
   `ResNet-50`) are not counted as numbers; `ALLOWED` lists the exceptions, each with its reason (today one:
   the year in "COCO 2017");
4. the generated files must be what `build.py` writes today, and the build log must show no unresolved
   reference, no line wider than its column, and **at most six pages**.

So when you edit a sentence: keep the numbers inside the wording the check knows, or add the new wording to
`SHORTENED` (if it is a part of a sentence of the full article) or to `check_short_only` (if it is new, rebuilt
there from the result files). The rule of item 3 is tested in `tests/unit/test_short_paper_coverage.py`.

State on 2026-12-06, after the fifth optimizer was added (D58), two deep reviews (D59 and D62; the last report is
`review/artigo-6p-final/REVIEW.md`), the two-panel Fig. 1 (D60), the co-authors and the IEEE conference template
(D62): the article ends on page 6, references included (2026-12-08); 367 checks passed, 0 failed. The fifth optimizer's numbers are checked by `check_fifth_arm` (in
`check_short_only`), rebuilt from `reports/coco_person/`, `paper/analysis/data/training_runs.csv` and
`experiments/quant_amp/runs/quant_amp_elo_celo2/record.json`; four of them were changed one at a time and each
change was reported.

Earlier state, 2026-12-01, after the wording pass of D53: 6 pages, 324 checks passed, 0 failed. Before that pass,
changing each of the 208 numbers of the text in turn was reported 208 times; the pass added two numbers
(704 and 116 ms, inside a fragment of the full check) and the mutation test was not run again.

## Left for the author

- The e-mail or ORCID of each author: the line was taken out of the author block for now (the author, 2026-12-08); the IEEE template has it as the last line of each block (D62).
  About 40 of the 668 points of the last column are free for them (measured on 2026-12-01, after D53).
- The venue's other rules: blind review, the template version. The six pages count the text only (the author,
  2026-12-05): `check_pages` reads the page of the label `text:end`, set after the last paragraph, from
  `main.aux`, and the PDF has seven pages with the references.
