# The article (IEEE conference format)

`main.tex` reports the Celo2-versus-AdamW study on COCO person segmentation as a two-column IEEE conference
paper (`IEEEtran`, American English). It is written from the frozen protocol (`docs/protocol.md`, tag
`protocol-v1`), the decision register (`docs/decisions.md`) and the committed report (`reports/coco_person/`).

No number in the article is typed without a check: the tables are generated from the result files, and every
number in the sentences is recomputed and compared with the text by `analysis/check_numbers.py`.

**What the article is about (decision D38).** The comparison of the two optimizers on a segmentation task. How
the split was protected against near-duplicate photographs is one paragraph of Section III-A and two sentences
of the limitations. The criteria, their thresholds and the audit are not in the article: they are in
`docs/protocol.md`, in decisions D08, D35 and D36, and in `docs/findings/2026-11-08-leakage-audit.md`.

## What is here

| Path | What it is | Edited by hand? |
|---|---|---|
| `main.tex` | the article | yes |
| `refs.bib` | the 33 references (all cited) | yes |
| `tables/*.tex` | the bodies of Tables I-VII | **no**, written by `analysis/tables.py` |
| `figures/fig1_training.pdf` | Fig. 1 | **no**, drawn by `analysis/figures.py` |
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

**Build status (2026-11-11).** `main.pdf` was compiled with Tectonic 0.17.0: 8 pages, US letter, text in
Times. LaTeX and BibTeX report no error, no unresolved citation or cross-reference and no line wider than its
column. Every page was rendered to an image and looked at. Only Tectonic was used: the pdfLaTeX command above and
Overleaf have not been tried.

The PDF file itself was inspected (with the PDF library of macOS): all 20 fonts are embedded as subsets, none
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
| Table III, micro Dice per fold | `tables/per_fold.tex` | `reports/coco_person/cv_validation.csv`, `primary.csv` | protocol |
| Table IV, test metrics | `tables/test_metrics.tex` | `reports/coco_person/metrics_summary.csv`, `per_fold.csv` | protocol |
| Table V, validation score by step | `tables/convergence.tex` | `analysis/out/convergence.csv` | post hoc |
| Table VI, cost | `tables/cost.tex` | `analysis/out/cost.csv` | protocol |
| Table VII, ensembles by person size | `tables/strata.tex` | `analysis/out/strata.csv`, `image_counts.csv` | post hoc |
| Fig. 1a, learning-rate screen | `figures/fig1_training.pdf` | `analysis/data/training_runs.csv` | protocol |
| Fig. 1b, validation micro Dice | same file | `analysis/data/validation_history.csv` | protocol |
| Fig. 1c, training loss | same file | `analysis/data/train_windows.csv` | protocol, drawn as 1,250-step means |

The three post hoc analyses, as the article names them in "Statistical Analysis": the validation score by step
with its paired differences and the steps to a target score; the statistics of the training loss and of the
update size; the breakdown of the two fold ensembles by person-area bin. Their intervals are not adjusted for
the number of comparisons.

## The text check

`analysis/check_numbers.py` makes 257 checks (on 2026-11-11). Most are of four kinds.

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

**How well it covers the text.** Each of the 357 numbers typed in the body of `main.tex` was changed by one
digit, one at a time, and the checker was run on the changed text (a mutation test, 2026-11-11). It noticed 340
of the changes. The 17 it did not notice are not results:

- names: "ResNet18" (5 times), "COCO 2017" (4), `train2017`, "SHA-256" (2);
- layout: `\\[3pt]` (3);
- definitions: "$\pm 1$ standard deviation" in the caption of Fig. 1, "$1 - \text{Dice}$".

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

The hardware (one NVIDIA GeForce RTX 5070, 12 GB) is recorded in
`docs/findings/2026-10-27-dataset-and-source-facts.md`.

## References

All 33 entries of `refs.bib` are cited. Eight carry the mark `[V]` on the comment line before the entry: they
were copied from the research note above, where each was checked against its source on 2026-10-17. The other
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
2. **The statement on the use of AI** in the Acknowledgment. It names Claude (Anthropic) and says what it was
   used for. IEEE requires such a disclosure; confirm that it describes your use and that the target venue
   accepts it.
3. **The venue's rules**: page limit, blind review (the author block, `pdfauthor` in the preamble and the
   repository link would have to be removed), and its own template if it has one.
4. **Advisor and co-authors.** The author block has one name.
5. Read the Discussion critically. The numbers are checked; the interpretation is a draft.
6. **Layout, once the text is final.** Balance the two columns of the last page (`IEEEtran` documents
   `\IEEEtriggeratref` for this), and compile once with pdfLaTeX, the engine of the Overleaf template; this
   draft was compiled with Tectonic only.

Results of the pilot on the private CariesXrays data are not part of the article.
