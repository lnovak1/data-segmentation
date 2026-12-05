# The article (IEEE conference format)

`main.tex` reports the study of AdamW, Celo2 and ELO-Celo2 on COCO person segmentation, with a test of the
quantum-layer variant Quant-ELO-Celo2, as a two-column IEEE conference paper (`IEEEtran`, American English). It is written from the frozen protocol (`docs/protocol.md`, tag
`protocol-v1`), the decision register (`docs/decisions.md`) and the committed report (`reports/coco_person/`).

No number in the article is typed without a check: the tables are generated from the result files, and every
number in the sentences is recomputed and compared with the text by `analysis/check_numbers.py`.

**What the article is about (decisions D38, D42 and D47).** A comparison of AdamW, Celo2 and ELO-Celo2 on a
segmentation task that the papers of the two learned optimizers do not cover, and a test of a new variant,
Quant-ELO-Celo2 (ELO-Celo2 with a simulated 4-qubit layer in its update network, D43). The text keeps apart
what was planned when, wherever a comparison is reported: Celo2 against AdamW is the only comparison fixed
before any training ("primary"); ELO-Celo2 was added after that result was known (D39) and its two comparisons
were not planned ("added"); for Quant-ELO-Celo2 one comparison, against ELO-Celo2, was fixed before the arm had
any run, with three arms already scored (D44), and its result is "no gain". The tone is deliberately not
assertive (D47): results are stated as observations of this setting, with their limits beside them. How the
split was protected against near-duplicate photographs is one paragraph of Section III-A and two sentences
of the limitations. The criteria, their thresholds and the audit are not in the article: they are in
`docs/protocol.md`, in decisions D08, D35 and D36, and in `docs/findings/2026-11-08-leakage-audit.md`.

## What is here

| Path | What it is | Edited by hand? |
|---|---|---|
| `main.tex` | the article | yes |
| `refs.bib` | the 43 references (all cited) | yes |
| `tables/*.tex` | the bodies of Tables I-IX | **no**, written by `analysis/tables.py` |
| `figures/fig1_training.pdf` | Fig. 2, the training behavior (the file keeps the name it had as Fig. 1) | **no**, drawn by `analysis/figures.py` |
| `figures/fig_circuit.pdf` | Fig. 1, the circuit of the quantum layer | **no**, drawn by `tools/draw_quant_circuit.py --layout article` from the list of gates the simulator runs |
| `analysis/fetch_mlflow.py` | pulls training histories, run durations and the cost benchmark from MLflow (read-only) | |
| `analysis/data/*.csv` | what `fetch_mlflow.py` saved (committed, so the rest runs without the training PC) | no |
| `analysis/supplementary.py` | computes the convergence, cost and person-size tables from files | |
| `analysis/out/*.csv` | what `supplementary.py` computed | no |
| `analysis/tables.py` | writes `tables/*.tex` | |
| `analysis/figures.py` | draws Fig. 1 | |
| `analysis/check_numbers.py` | compares the text of `main.tex` with the result files | |

## Build

With a TeX distribution (TeX Live, MacTeX), from this folder:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

With [Tectonic](https://tectonic-typesetting.github.io) (one command; it downloads the packages it needs). The
two options keep `main.log` and `main.blg`, which the text check reads:

```bash
tectonic --keep-logs --keep-intermediates main.tex
```

On Overleaf: upload `main.tex`, `refs.bib`, `tables/` and `figures/`; `IEEEtran` is preinstalled, the compiler
is pdfLaTeX.

**Build status (2026-11-22).** After the corrections of the review (decision D48) and the framing of
Quant-ELO-Celo2 as the study's proposal (D49) `main.pdf` was compiled with
Tectonic 0.17.0: 15 pages, with no error, no unresolved citation or cross-reference and no line wider than its
column; the pages were not rendered to images and looked at after these corrections. The paragraph below
describes the build of 2026-11-19, before them.

**Build status (2026-11-19).** `main.pdf` was compiled with Tectonic 0.17.0: 13 pages, US letter, text in
Times (8 pages with two optimizers, 10 with three; decisions D42 and D47 leave the cut to a venue's limit for
later). LaTeX and BibTeX report no error, no unresolved citation or cross-reference and no line wider than its
column. Pages 1, 5 and 7 to 10, which hold the title, the two figures and all the tables but the first two,
were rendered to images and looked at after the rewrite; pages 2 to 4, 6 and 11 to 13 were not. Only Tectonic
was used: the pdfLaTeX command above and Overleaf have not been tried.

The PDF file of 2026-11-11 was inspected (with the PDF library of macOS; not repeated on 2026-11-16 or 2026-11-19): all 20 fonts are embedded as subsets, none
is a Type 3 font (IEEE asks for both; `figures.py` sets `pdf.fonttype` to 42 for this), the text can be
extracted, the file is not encrypted, and its properties carry the title and the author.

The first compile showed two defects that no check of the source had found. Both are fixed, and both are now
checked (see "The text check"):

- **BibTeX dropped eight references.** The mark `% [V]` stood after the key of the entry. BibTeX has no comment
  inside an entry: it skipped the rest of each one and printed the reference without author or title. The mark
  now stands on a line of its own before the entry.
- **The text was set in Computer Modern, not Times.** `IEEEtran` asks for Times in a font encoding that XeTeX
  (the engine of Tectonic) does not load, and the replacement is reported only in the log. `main.tex` now loads
  the T1 encoding before the class. With Times, which is narrower, the two tables that were 4 pt and 7 pt wider
  than their column fit.

Four changes followed from reading the pages and the file: the numbers of the abstract are typed as text (in
math mode they were printed lighter than the bold paragraph), two references keep their capitals ("MIT
License", "Segmentation Models Pytorch"), and the title and the author are written to the properties of the
PDF (`\hypersetup` in the preamble; they were empty).

Known and left as they are:

- the number of Eq. (8) is printed below its two rows of definitions, because the block fills the column;
- the two columns of the last page are not balanced (see "Before submitting");
- four lines and one page are loosely spaced (`Underfull` in the log, badness 1,360 to 4,739).

## Regenerate the numbers

From the repository root, in this order. Only the first step needs the training PC; the others read files.

```bash
SEGSTUDY_TRACKING_URI=http://<training-pc>:5000 uv run python paper/analysis/fetch_mlflow.py
```

```bash
uv run python paper/analysis/supplementary.py
```

```bash
uv run python paper/analysis/figures.py
```

```bash
uv run python tools/draw_quant_circuit.py --layout article --out paper/figures
```

```bash
uv run python paper/analysis/tables.py
```

```bash
uv run python paper/analysis/check_numbers.py
```

Run the last one after **any** change to `main.tex` or to the results. It exits with status 1 and lists the
sentences that no longer agree with the data.

## Where each table and figure comes from

"Protocol" means the frozen protocol asked for the quantity. "Post hoc" means it was added while the article was
written, after the test results were known (decision D37); the article labels those analyses exploratory.

| In the article | File | Source | Kind |
|---|---|---|---|
| Table I, images per set and person-area bin | `tables/data_split.tex` | `manifests/coco_person_v1.json` | protocol |
| Table II, learning-rate screen | `tables/lr_screen.tex` | `analysis/data/training_runs.csv` | protocol |
| Table III, micro Dice per fold | `tables/per_fold.tex` | `reports/coco_person/cv_validation.csv`, `per_fold.csv` | protocol |
| Table IV, paired differences per fold | `tables/paired_differences.tex` | `reports/coco_person/primary.csv` (primary), `added_arms.csv` (the four other comparisons) | protocol; ELO-Celo2's two rows and Quant-ELO-Celo2 minus AdamW were not planned (D39, D44) |
| Table V, test metrics | `tables/test_metrics.tex` | `reports/coco_person/metrics_summary.csv`, `per_fold.csv` | protocol |
| Table VI, validation score by step | `tables/convergence.tex` | `analysis/out/convergence.csv` | post hoc |
| Table VII, cost | `tables/cost.tex` | `analysis/out/cost.csv` | protocol |
| Table VIII, ensembles by person size | `tables/strata.tex` | `analysis/out/strata.csv` | post hoc |
| Table IX, differences by person size | `tables/strata_differences.tex` | `analysis/out/strata.csv` | post hoc |
| Fig. 1, the circuit of the quantum layer | `figures/fig_circuit.pdf` | `src/quantlo/layer.py` (`gate_sequence()`) | design (D43) |
| Fig. 2a, learning-rate screen | `figures/fig1_training.pdf` | `analysis/data/training_runs.csv` | protocol |
| Fig. 2b, validation micro Dice | same file | `analysis/data/validation_history.csv` | protocol |
| Fig. 2c, training loss | same file | `analysis/data/train_windows.csv` | protocol, drawn as 1,250-step means |

Every table and panel has the four optimizers; in the tables the fourth is written "Q-ELO-Celo2". Tables VI and
IX show, for it, its planned comparison only (against ELO-Celo2). In the supplementary tables (`analysis/out/`),
the columns of the primary pair keep their plain names and the columns of the added arms carry the pair in
their name; nothing that existed before the fourth arm was renamed. The docstring of `supplementary.py`
explains the rule.

**The cost benchmark was run three times.** The update costs of Table VII come from the job of 2026-11-19,
which measured the four optimizers together. The first job (2026-11-08, Celo2 and AdamW only) gave 76.8 and
2.0 ms, and the second (2026-11-16, three optimizers) 83.1, 2.3 and 91.7 ms; the article quotes the two earlier
Celo2 figures in its limitations as a measure of how much one job differs from another (D42, D47).

**The meta-training of Quant-ELO-Celo2** is not regenerated by these scripts. The article's numbers about it
(duration, the check on the four meta-training tasks, how far the angles moved) are read from
`metatrain/runs/quant_elo_celo2/record.json`; `docs/findings/2026-11-17-quant-elo-celo2-metatraining.md`
describes the run.

The three post hoc analyses, as the article names them in "Statistical Analysis": the validation score by step
with its paired differences and the steps to a target score; the statistics of the training loss and of the
update size; the breakdown of the fold ensembles by person-area bin. Their intervals are not adjusted for
the number of comparisons. They cover the four optimizers.

## The text check

`analysis/check_numbers.py` makes 483 checks (on 2026-11-22; 477 on 2026-11-21, after the corrections of the review, which added
the section "corrections after the review (D48)"; 433 on 2026-11-19; 257 with two optimizers, 350 with three). Most are
of four kinds. The numbers of the added arms have their own sections, "the added arm, ELO-Celo2" and "the
fourth arm, Quant-ELO-Celo2"; the latter also compares the description of the circuit with the constants of
`src/quantlo/layer.py` and the meta-training figures with the run's record.

| Kind | What it does | Example |
|---|---|---|
| `says` | builds a sentence fragment from recomputed numbers, with the article's rounding, and requires it to occur in `main.tex` | `0.8616 \pm 0.0019` from `primary.csv` |
| `holds` | requires a claim made in words to be true of the data | "AdamW was ahead on every fold" |
| `recorded` | requires a number that exists only in a prose record or in a line of source code to still be written there | the 4.5 GPU-hours of Celo2's meta-training, noted from its paper |
| equations | writes the printed formula in NumPy and compares it with the function the runs used | the loss (1) and the schedule (2) |

It also checks the source itself: ASCII only, every `\cite` key in `refs.bib` and every entry cited, no `%`
comment inside an entry of `refs.bib`, every `\ref` defined, every table and figure referred to in the text,
every `\input` and figure file present, no number of the abstract in math mode, the title and the author of
the PDF's properties equal to those printed, and every file in `tables/` equal to what `tables.py` writes now.

**The build.** Four of the checks read the log of the last compile (`main.log`, `main.blg`): BibTeX skipped no
reference and gave no warning, every citation and cross-reference was resolved, no line or table is wider
than its column, and no font was replaced. They run only if the build is newer than `main.tex`, `refs.bib`
and the tables; otherwise the script says that it skipped them and why. Compile, then run the check.

**How well it covers the text.** Each number typed in the body of `main.tex` was changed by one digit, one at
a time, and the checks were run on the changed text (a mutation test, repeated on 2026-11-19 after the
rewrite for four optimizers). Of 498 numbers, the checks noticed 486 changes. The first run of that day showed
seven numbers of the new text that no check covered (the sizes of the two classical layers of the update
network, the $8 \times 8$ of the meta-training tasks, one mention of the 1,250-step window); checks were added
for them. The 12 changes that go unnoticed are not results:

- names: "COCO 2017" (4 times), "ViT-B/16";
- layout: `\\[3pt]` (4);
- definitions: "each in $[-1, 1]$" in the caption of Fig. 1, "$\pm 1$ standard deviation" in the caption of
  Fig. 2, "$1 - \text{Dice}$".

The counts of 2026-11-11 (357 numbers, 340 noticed) and of 2026-11-16 (466 numbers, 440 noticed) each used
another way of finding the numbers in the source, so the three totals are not comparable: this time a digit
that follows a letter, a hyphen or a brace is taken as part of a name or of a formula ("ResNet-50", "SHA-256",
"fold-0", the subscripts of the equations), and is not counted.

What no script can check is the wording of the argument: whether a conclusion follows from the numbers is for
the author and the reviewers to judge.

## Numbers quoted from other papers

These cannot be recomputed. Each was read at its source and written down in one of the project's two research
notes; the checker verifies that the article still says what the notes say.

| In the article | Source | Read |
|---|---|---|
| Celo2: meta-trained in 4.5 GPU-hours; four MLP classifiers of 8 x 8 images; language models up to 1.3 billion parameters; learning rate searched over [1e-5, 1e-3]; about 1.3 times the run time of Adam; update network with two hidden layers of eight units | `docs/research/2026-10-17-celo2-facts-and-bibliography.md` (arXiv:2602.19142 and the official code) | 2026-10-17 |
| Liu et al.: AdamW's update has a root mean square of about 0.2 to 0.4 | same note, section 8 (arXiv:2502.16982) | 2026-10-17 |
| VeLO: about four thousand TPU-months | `docs/research/2026-11-11-article-literature-facts.md` (abstract of arXiv:2211.09760) | 2026-11-11 |
| Schmidt et al.: fifteen optimizers, eight problems; several optimizers with default settings work about as well as tuning one | same note (abstract and Sections 1-2 of arXiv:2007.01547 v6) | 2026-11-11 |

| ELO paper: top-1 accuracy on ImageNet-1K from scratch, AdamW / Celo2 / ELO-Celo2: 75.81 / 75.76 / 76.11% (ResNet-50) and 74.03 / 75.86 / 76.42% (ViT-B/16) | `docs/research/2026-11-14-celo-family-characteristics.md`, section 4.2 (Table 1 of arXiv:2607.06772 v5) | 2026-11-14, through a page extraction of the PDF: **compare the six numbers with the PDF before submitting** |

The hardware (one NVIDIA GeForce RTX 5070, 12 GB) is recorded in
`docs/findings/2026-10-27-dataset-and-source-facts.md`.

## References

All 51 entries of `refs.bib` are cited. `liu2024quantumtrain` was added on 2026-11-22, when the paragraph on
quantum circuits in learned optimizers was rewritten (D49); its title and authors were compared that day with the
arXiv record, and what the article says about it is taken from its abstract and from
`docs/research/2026-11-14-quantum-learned-optimizer-literature.md`. An arXiv search that day found no study that
uses a circuit inside a per-parameter learned update rule for a classical network. Seven were added on 2026-11-21 with the corrections of the review (D48):
`goyal2017warmup`, `metz2022practical`, `rezk2023velo`, `kristiansen2024narrowing`, `janson2025pylo`,
`qu2026muon` and `nadeau2003inference`. The six preprints were compared that day with the arXiv records (title
and authors), and what the article says about `rezk2023velo`, `kristiansen2024narrowing` and `qu2026muon` is
taken from their abstracts; `nadeau2003inference` (Machine Learning 52(3), 239-281) was entered from memory of
the journal record and should be checked against the publisher's page. Of the 43 earlier entries:

All 43 earlier entries are cited. Eight were added on 2026-11-19 for the fourth optimizer (the subsection
"Parameterized Quantum Circuits in Learned Models"): `chen2025qlstm`, `lin2025quantumsequence`,
`pamuk2025superpositional`, `perezsalinas2020reuploading`, `mcclean2018barren`, `cerezo2021variational`,
`bowles2024better` and `bergholm2018pennylane`. Their titles, authors and journal references were compared with
their arXiv abstract pages that day; what the article says about each is taken from its abstract, and for the
first three from `docs/research/2026-11-14-quantum-learned-optimizer-literature.md`. Of the other 35, eight carry the mark `[V]` on the comment line before the entry: they
were copied from the research note above, where each was checked against its source on 2026-10-17. Two were
added on 2026-11-16 for the third optimizer, `huang2026elo` (arXiv:2607.06772, authors and title from the
arXiv page and the citation entry in the repository's README) and `huang2026elocode` (the repository
github.com/xiaol827/ELO, Apache-2.0, and the model page of the pinned weights). The other
25 were checked on 2026-11-11:

| Key | Checked against | Note |
|---|---|---|
| `andrychowicz2016learning` | NeurIPS proceedings | vol. 29, pp. 3981-3989 |
| `metz2022velo` | arXiv:2211.09760 | no published version found |
| `vicol2021pes` | PMLR v139 | |
| `kingma2015adam` | arXiv:1412.6980 | |
| `loshchilov2017sgdr` | arXiv:1608.03983 | |
| `shazeer2018adafactor` | PMLR v80 | |
| `jordan2024muon` | the author's page, kellerjordan.github.io/posts/muon | a web post, not a paper |
| `schmidt2021descending` | PMLR v139 | |
| `choi2019empirical` | arXiv:1910.05446 | cited as a preprint; no published version found |
| `dahl2023algoperf` | arXiv:2306.07179 | no published version found |
| `bouthillier2021variance` | MLSys 2021 proceedings | |
| `bengio2004variance` | JMLR vol. 5 | |
| `efron1993bootstrap` | Library of Congress record 93004489 | |
| `zauner2010phash` | phash.org and the title page of the thesis | master's thesis, Hagenberg, July 2010 |
| `lin2014coco` | Springer and Crossref | **the LNCS volume (8693) is not in the Crossref record**; it comes from the header of the Springer PDF as shown in a search result. Confirm it on the publisher's page |
| `russakovsky2015imagenet` | Crossref | |
| `ioffe2015batchnorm` | PMLR v37 | |
| `milletari2016vnet` | Crossref, 10.1109/3DV.2016.79 | |
| `dice1945measures` | Crossref, 10.2307/1932409 | |
| `maierhein2024metrics` | Crossref, 10.1038/s41592-023-02151-z | |
| `bradbury2018jax` | the citation file of jax-ml/jax | 12 authors |
| `heek2020flax` | the README of google/flax | the README's current citation: version 0.12.12, year 2026 (the installed version) |
| `deepmind2020jax` | the README of google-deepmind/optax | |
| `pedregosa2011sklearn` | JMLR vol. 12 and the project's citation file | |
| `zaharia2018mlflow` | IEEE Data Eng. Bull. 41(4), pp. 39-45, and the project's citation file | |

dblp was not consulted. Before submission, look once more for published versions of the three preprints
(`metz2022velo`, `choi2019empirical`, `dahl2023algoperf`).

## Before submitting

The article is a complete draft, not a camera-ready paper. Left for the author:

1. **Six placeholders**, printed in bold between brackets in the PDF: the affiliation (three lines), the
   e-mail address, where the code and data are available, and the funding and acknowledgments. The checker lists
   them at every run.
2. **The venue's rules**: the page limit (the draft has 10 pages), blind review (the author block, `pdfauthor` in the preamble and the
   repository link would have to be removed), and its own template if it has one.
3. **Advisor and co-authors.** The author block has one name.
4. Read the Discussion critically. The numbers are checked; the interpretation is a draft. The paragraphs on
   ELO-Celo2 and on Quant-ELO-Celo2 ("ELO-Celo2", "The quantum-layer variant", "What differs between the learned
   optimizers"), the related-work subsection on quantum circuits and the Methods subsection of the variant are
   new and unreviewed by the author. The search behind "we did not find a study..." was two arXiv queries
   (`docs/research/2026-11-14-quantum-learned-optimizer-literature.md`); repeat it on IEEE Xplore and Scopus.
5. **Layout, once the text is final.** Balance the two columns of the last page (`IEEEtran` documents
   `\IEEEtriggeratref` for this), and compile once with pdfLaTeX, the engine of the Overleaf template; this
   draft was compiled with Tectonic only.

Results of the pilot on the private CariesXrays data are not part of the article.
