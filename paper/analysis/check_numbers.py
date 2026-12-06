"""Check the article's text against the result files: every number typed in ``paper/main.tex`` is recomputed.

The tables of the article are generated (``tables.py``), so they cannot disagree with the results. The
sentences are typed by hand, and a typed number goes stale as soon as a result changes or a sentence is
edited. This script closes that gap. Run it from the repository root, after ``tables.py``::

    uv run python paper/analysis/check_numbers.py

It prints how many checks passed and lists every one that failed, and it exits with status 1 if any failed.
There are three kinds of check:

``says``
    A sentence fragment is built from numbers recomputed here, with the rounding of the article, and must
    occur in ``main.tex``. Example: the test micro Dice of the two arms is recomputed from
    ``reports/coco_person/primary.csv`` and the fragment ``0.8616 \\pm 0.0019`` is searched in the text.
    If the result changes, the fragment changes and is no longer found.
``holds``
    A claim the article makes in words ("AdamW was ahead on every fold") must be true of the data.
``recorded``
    A number that exists only in a prose record (what the Celo2 paper reports, noted with its source) or in
    a line of source code (the tolerance of the parity test) must still be written there.

The two equations that define what was trained, the loss and the learning-rate schedule, are checked in a
fourth way: the printed formula is written out in NumPy and compared with the function the runs used.

The script also checks the source itself: ASCII only, every citation, cross-reference and input file resolved,
no ``%`` comment inside an entry of ``refs.bib``, the generated tables up to date. And when the article was
compiled after its last change, it reads the log of that build (``main.log``, ``main.blg``): BibTeX skipped no
reference, nothing is unresolved, no line is wider than its column, no font was replaced. The first compile
of the article failed three of these four, and none of them shows in the source.

Where each number comes from: the report (``reports/coco_person/``), the manifest, the configuration, the
tables of ``fetch_mlflow.py`` (``data/``) and of ``supplementary.py`` (``out/``), the model, and the source
code of the two optimizers. Numbers quoted from other papers cannot be recomputed. They are compared with
the project's two research notes (``docs/research/``), which record where each was read;
``paper/README.md`` lists them with their source.

The script reads files only (no MLflow, no GPU; it builds the model once to count its parameters). It is
not part of the test suite: it tests the article, not the code.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.metadata
import inspect
import io
import itertools
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path

import celo2_optax
import jax
import numpy as np
import scipy.stats

import quantlo.layer
import segstudy.bench
import segstudy.data.augment
import segstudy.losses
import segstudy.model
import segstudy.optim.adamw
import segstudy.optim.celo2
import segstudy.optim.elo_celo2
from segstudy.config import load_config
from segstudy.model import init_variables
from segstudy.optim.schedule import make_schedule
from segstudy.stats import BOOTSTRAP_SEED, paired_fold_difference

ARMS = ("celo2", "adamw")  # the primary arms: the comparison fixed before training
ELO = "elo_celo2"  # the arm added after the primary result (decision D39)
ALL = (*ARMS, ELO)
QUANT = "quant_elo_celo2"  # the arm added after ELO-Celo2 (decisions D43, D44)
FOUR = (*ALL, QUANT)
SUMMARY_ROWS = {"mean": "mean", "sd": "sd", "ci95_lo": "lo", "ci95_hi": "hi"}  # primary.csv row -> statistic
WORDS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
)  # fmt: skip

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAPER = REPO / "paper"
REPORT = REPO / "reports" / "coco_person"
MANIFEST = REPO / "manifests" / "coco_person_v1.json"
CONFIG = REPO / "configs" / "coco_person.cfg"
PC_CHECKS = REPO / "docs" / "findings" / "2026-11-08-pc-checks.md"
RESEARCH = REPO / "docs" / "research" / "2026-10-17-celo2-facts-and-bibliography.md"
LITERATURE = REPO / "docs" / "research" / "2026-11-11-article-literature-facts.md"
CELO_FAMILY = REPO / "docs" / "research" / "2026-11-14-celo-family-characteristics.md"  # what the ELO paper reports
DECISIONS = REPO / "docs" / "decisions.md"
MACHINE = REPO / "docs" / "findings" / "2026-10-27-dataset-and-source-facts.md"
DATA = HERE / "data"
OUT = HERE / "out"


# ------------------------------------------------------------------------------------------- the checker


def collapse(text: str) -> str:
    """The text with every run of spaces and line breaks replaced by one space (LaTeX ignores line breaks)."""
    return " ".join(text.split())


def without_comments(tex: str) -> str:
    """LaTeX source without its comments: a ``%`` and the rest of its line, unless the ``%`` is escaped."""
    return re.sub(r"(?<!\\)%.*", "", tex)


class Checks:
    """Counts the checks that pass and keeps the ones that fail, with the section they belong to."""

    def __init__(self, tex: str) -> None:
        self.tex = collapse(without_comments(tex))
        self.section = ""
        self.passed = 0
        self.failed: list[str] = []

    def _record(self, ok: bool, message: str, source: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failed.append(f"[{self.section}] {message}\n        source: {source}")

    def says(self, fragment: str, source: str) -> None:
        """``main.tex`` must contain ``fragment``, whose numbers were recomputed from ``source``."""
        self._record(collapse(fragment) in self.tex, f"the text does not say: {collapse(fragment)}", source)

    def holds(self, condition: bool, claim: str, source: str) -> None:
        """``claim``, which the article makes in words, must be true of the data in ``source``."""
        self._record(bool(condition), f"not true of the data: {claim}", source)

    def recorded(self, path: Path, phrase: str) -> None:
        """The prose record ``path`` must still contain ``phrase``."""
        self._record(phrase in collapse(path.read_text()), f"the record no longer says: {phrase}", rel(path))


# ----------------------------------------------------------------------------------------------- helpers


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def f(value: float, digits: int = 4) -> str:
    """A number with a fixed number of decimal places: 0.86160 -> ``0.8616``."""
    return f"{value:.{digits}f}"


def s(value: float, digits: int = 4) -> str:
    """A difference, with its sign always shown: -0.00318 -> ``-0.0032``."""
    return f"{value:+.{digits}f}"


def signed_text(value: float, digits: int = 4) -> str:
    """A difference typed outside math mode, with only its sign in math: -0.00318 -> ``$-$0.0032``."""
    return f"${'-' if value < 0 else '+'}${abs(value):.{digits}f}"


def n(value: float) -> str:
    """An integer with a thousands separator: 19859 -> ``19,859``."""
    return f"{round(value):,}"


def lr_tex(lr: float) -> str:
    """A learning rate of the half-decade grid as LaTeX: 1e-05 -> ``10^{-5}``, 3e-06 -> ``3 \\times 10^{-6}``."""
    exponent = math.floor(math.log10(lr) + 1e-9)
    mantissa = round(lr / 10**exponent)
    power = f"10^{{{exponent}}}"
    return power if mantissa == 1 else rf"{mantissa} \times {power}"


def mean_sd(values: np.ndarray) -> tuple[float, float]:
    """Mean and sample standard deviation (n - 1), as everywhere in the study."""
    return float(np.mean(values)), float(np.std(values, ddof=1))


# ------------------------------------------------------------------------- the sources, each read once


@cache
def config() -> dict:
    return load_config(CONFIG)


@cache
def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


@cache
def test_dice() -> dict[str, np.ndarray]:
    """Test micro Dice of the five fold models of each arm, in fold order (the report's primary table)."""
    rows = [r for r in read_csv(REPORT / "primary.csv") if r["fold"].isdigit()]  # the others are summary rows
    rows.sort(key=lambda r: int(r["fold"]))
    return {arm: np.array([float(r[f"{arm}_test_dice_micro"]) for r in rows]) for arm in ARMS}


@cache
def test_dice_all() -> dict[str, np.ndarray]:
    """Test micro Dice of the five fold models of the four arms, in fold order (the report's per-fold table)."""
    rows = [r for r in read_csv(REPORT / "per_fold.csv") if r["fold"].isdigit()]
    rows.sort(key=lambda r: int(r["fold"]))
    return {arm: np.array([float(r["test/dice_micro"]) for r in rows if r["arm"] == arm]) for arm in FOUR}


@cache
def ensemble_dice() -> dict[str, float]:
    """Test micro Dice of the fold ensemble of each arm."""
    rows = read_csv(REPORT / "per_fold.csv")
    return {r["arm"]: float(r["test/dice_micro"]) for r in rows if r["fold"] == "ensemble"}


@cache
def training_runs() -> list[dict[str, str]]:
    """The training runs of the four optimizers of this article (the data also hold the fifth arm, D54/D58)."""
    return [r for r in read_csv(DATA / "training_runs.csv") if r["arm"] in FOUR]


@cache
def fold_runs() -> dict[str, list[dict[str, str]]]:
    """The five cross-validation runs of each arm, in fold order, as rows of ``training_runs.csv``."""
    by_id = {r["run_id"]: r for r in training_runs()}
    chosen = sorted(read_csv(REPORT / "cv_validation.csv"), key=lambda r: int(r["fold"]))
    return {arm: [by_id[r["run_id"]] for r in chosen if r["arm"] == arm] for arm in FOUR}


@cache
def screen() -> dict[str, dict[float, float]]:
    """Learning-rate screen: for each arm, best validation micro Dice on fold 0 by learning rate."""
    return {
        arm: {
            float(r["lr"]): float(r["best_val_dice"])
            for r in training_runs()
            if r["arm"] == arm and r["stage"] == "screen"
        }
        for arm in FOUR
    }


@cache
def best_lr() -> dict[str, float]:
    return {arm: max(scores, key=lambda lr: scores[lr]) for arm, scores in screen().items()}


@cache
def parameters() -> dict:
    """The trainable parameters of the model, with random values: only their shapes and types are used here."""
    return init_variables(jax.random.PRNGKey(0))["params"]


@cache
def model_sizes() -> dict[str, int]:
    """Number of parameters of the model, of its parts and of its tensors with one axis or more."""
    params = parameters()
    leaves = jax.tree.leaves(params)
    return {
        "total": sum(leaf.size for leaf in leaves),
        "encoder": sum(leaf.size for leaf in jax.tree.leaves(params["encoder"])),
        "kernels": sum(leaf.ndim >= 2 for leaf in leaves),
        "convolution_kernels": sum(leaf.ndim == 4 for leaf in leaves),
        "vectors": sum(leaf.ndim == 1 for leaf in leaves),
        "vector_parameters": sum(leaf.size for leaf in leaves if leaf.ndim == 1),
        "float32": int(all(leaf.dtype == np.float32 for leaf in leaves)),
    }


@cache
def durations() -> dict[str, np.ndarray]:
    """Duration in minutes of every training run of each arm."""
    return {arm: np.array([float(r["minutes"]) for r in training_runs() if r["arm"] == arm]) for arm in FOUR}


@cache
def mean_learning_rate(arm: str) -> float:
    """The learning rate of an arm's cross-validation runs, averaged over the steps of its schedule."""
    train = config()["train"]
    schedule = make_schedule(best_lr()[arm], train["max_steps"], train["warmup_frac"])
    return float(np.mean(schedule(np.arange(train["max_steps"]))))


@cache
def celo2_features() -> int:
    """Number of inputs of the Celo2 network per parameter entry: the widths of its first-layer weights."""
    theta = celo2_optax.Celo2Transformation().init_meta_params(jax.random.PRNGKey(0))["ff_mod_stack"]["~"]
    return sum(weight.shape[0] for name, weight in theta.items() if name.startswith("w0__"))


def longer_percent() -> float:
    """How much longer a Celo2 training run is than an AdamW run, in percent of the AdamW run."""
    minutes = durations()
    return (minutes["celo2"].mean() / minutes["adamw"].mean() - 1) * 100


# ----------------------------------------------------------------------------------- the primary result


def check_primary(c: Checks) -> None:
    c.section = "primary result"
    source = rel(REPORT / "primary.csv")
    dice = test_dice()
    (c_mean, c_sd), (a_mean, a_sd) = mean_sd(dice["celo2"]), mean_sd(dice["adamw"])
    d = paired_fold_difference(dice["celo2"], dice["adamw"])
    differences = dice["celo2"] - dice["adamw"]

    # The interval is the article's equation (eq:interval), with the t quantile it prints.
    t = float(scipy.stats.t.ppf(0.975, 4))
    half = t * d["sd"] / math.sqrt(5)
    c.says(rf"t_{{0.975,\,4}} = {t:.3f}", "scipy.stats.t.ppf(0.975, 4)")
    c.holds(
        math.isclose(d["lo"], d["mean"] - half) and math.isclose(d["hi"], d["mean"] + half),
        "the interval is mean -/+ t(0.975, 4) * sd / sqrt(5)",
        "segstudy.stats.paired_fold_difference",
    )
    c.holds(len(differences) == 5 and bool((differences < 0).all()), "AdamW was ahead on all five folds", source)
    printed = {r["fold"]: float(r["difference"]) for r in read_csv(REPORT / "primary.csv") if not r["fold"].isdigit()}
    c.holds(
        all(math.isclose(printed[key], d[name]) for key, name in SUMMARY_ROWS.items()),
        "the summary rows of primary.csv are the statistics recomputed here from its five fold rows",
        source,
    )

    # The report's other tables must tell the same story as primary.csv.
    per_fold = {(r["arm"], r["fold"]): float(r["test/dice_micro"]) for r in read_csv(REPORT / "per_fold.csv")}
    summary = {(r["arm"], r["metric"]): r for r in read_csv(REPORT / "metrics_summary.csv")}
    for arm, (mean, sd) in zip(ARMS, ((c_mean, c_sd), (a_mean, a_sd)), strict=True):
        c.holds(
            all(math.isclose(per_fold[(arm, str(k))], dice[arm][k]) for k in range(5)),
            f"per_fold.csv and primary.csv give the same test micro Dice for {arm}",
            rel(REPORT / "per_fold.csv"),
        )
        row = summary[(arm, "test/dice_micro")]
        c.holds(
            math.isclose(float(row["mean"]), mean) and math.isclose(float(row["sd"]), sd),
            f"metrics_summary.csv gives the mean and sd of primary.csv for {arm}",
            rel(REPORT / "metrics_summary.csv"),
        )

    interval = rf"$[{s(d['lo'])}, {s(d['hi'])}]$"
    # The abstract is set in bold text. Its numbers are typed as text, with only the signs in math mode:
    # a whole number in math mode is printed in the lighter math font and stands out of the paragraph.
    c.says(
        rf"The test micro Dice was {f(a_mean)} $\pm$ {f(a_sd)} for AdamW, {f(c_mean)} $\pm$ {f(c_sd)} for Celo2,",
        source,
    )
    c.says(
        rf"Paired by fold, Celo2 was {f(-d['mean'])} below AdamW (95\% confidence interval "
        f"[{signed_text(d['lo'])}, {signed_text(d['hi'])}])",
        source,
    )
    abstract = c.tex[c.tex.index(r"\begin{abstract}") : c.tex.index(r"\end{abstract}")]
    in_math = abstract.split("$")[1::2]  # the text between the 1st and 2nd dollar sign, the 3rd and 4th, ...
    c.holds(
        not any(re.search(r"\d", part) for part in in_math),
        f"no number of the abstract is typed in math mode ({[part for part in in_math if re.search(r'\d', part)]})",
        rel(PAPER / "main.tex"),
    )
    c.says(  # introduction
        f"its test micro Dice was {f(-d['mean'])} below that of AdamW, with AdamW ahead on all five folds", source
    )
    c.says(  # results
        rf"The test micro Dice of Celo2 was ${f(c_mean)} \pm {f(c_sd)}$ and that of AdamW ${f(a_mean)} \pm {f(a_sd)}$",
        source,
    )
    c.says(
        f"AdamW was ahead on all five folds, by {f(-differences.max())} to {f(-differences.min())}",
        source,
    )
    c.says(
        rf"was $\bar{{d}} = {s(d['mean'])}$ with $s_d = {f(d['sd'])}$ and a 95\% interval of {interval}",
        source,
    )
    error_increase = ((1 - c_mean) / (1 - a_mean) - 1) * 100
    c.says(rf"Celo2 was {error_increase:.1f}\% worse ({f(1 - c_mean)} against {f(1 - a_mean)})", source)
    c.says(  # discussion
        f"{f(-d['mean'])} Dice ({-d['mean'] * 100:.1f} percentage points) ahead of Celo2 on the test set", source
    )
    c.says(rf"Celo2 to within {-d['mean'] / a_mean * 100:.1f}\% of its Dice", source)
    c.holds(
        all(1.25 <= -d["mean"] / sd <= 1.75 for sd in (c_sd, a_sd)),
        "the difference is about one and a half times the sd between the five models of one optimizer",
        source,
    )
    c.says(  # conclusion
        rf"AdamW was ahead of Celo2 by {f(-d['mean'])} test micro Dice (95\% interval of the paired difference "
        f"{interval}),"
        " on all five folds",
        source,
    )


def check_other_metrics(c: Checks) -> None:
    c.section = "other test metrics"
    source = rel(REPORT / "metrics_summary.csv")
    mean = {(r["arm"], r["metric"]): float(r["mean"]) for r in read_csv(REPORT / "metrics_summary.csv")}
    metrics = sorted({metric for _, metric in mean})

    def gap(metric: str) -> float:
        """AdamW minus Celo2, so that a positive gap means AdamW is ahead."""
        return mean[("adamw", metric)] - mean[("celo2", metric)]

    adamw_higher = [metric for metric in metrics if gap(metric) > 0]
    c.says(
        f"AdamW had the higher mean in {WORDS[len(adamw_higher)]} of the {WORDS[len(metrics)]} metrics; "
        f"the exception is macro recall, where the two differ by {f(-gap('test/recall_mean'))}",
        source,
    )
    c.holds(set(metrics) - set(adamw_higher) == {"test/recall_mean"}, "the exception is macro recall", source)
    c.holds(
        all(gap(f"test/{name}_mean") > gap(f"test/{name}_micro") for name in ("dice", "iou", "precision")),
        "for Dice, IoU and precision the gap is larger in the per-image form than in the pooled one",
        source,
    )
    c.says(f"{f(gap('test/dice_mean'))} in macro Dice and {f(gap('test/precision_mean'))} in macro precision", source)


def check_validation_and_ensembles(c: Checks) -> None:
    c.section = "validation scores and ensembles"
    source = rel(REPORT / "cv_validation.csv")
    rows = sorted(read_csv(REPORT / "cv_validation.csv"), key=lambda r: int(r["fold"]))
    best = {arm: np.array([float(r["best_val_dice"]) for r in rows if r["arm"] == arm]) for arm in ARMS}
    (c_mean, c_sd), (a_mean, a_sd) = mean_sd(best["celo2"]), mean_sd(best["adamw"])
    d = paired_fold_difference(best["celo2"], best["adamw"])
    c.says(
        rf"averaged ${f(c_mean)} \pm {f(c_sd)}$ for Celo2 and ${f(a_mean)} \pm {f(a_sd)}$ for AdamW, "
        rf"a paired difference of ${s(d['mean'])}$ with a 95\% interval of $[{s(d['lo'])}, {s(d['hi'])}]$",
        source,
    )
    celo2_ahead = [k for k in range(5) if best["celo2"][k] > best["adamw"][k]]
    c.holds(len(celo2_ahead) == 1, "Celo2 had the higher best validation score on exactly one fold", source)
    c.says(f"Celo2 was ahead on fold~{celo2_ahead[0]}", source)

    source = rel(REPORT / "bootstrap.csv")
    boot = read_csv(REPORT / "bootstrap.csv")[0]
    ensemble, single = ensemble_dice(), {arm: float(test_dice()[arm].mean()) for arm in ARMS}
    difference = ensemble["celo2"] - ensemble["adamw"]
    c.holds(math.isclose(float(boot["diff"]), difference), "the bootstrap is of the two ensembles' difference", source)
    c.holds(int(boot["seed"]) == BOOTSTRAP_SEED, "the bootstrap used the study's fixed seed", source)
    c.says(rf"({n(int(boot['n_resamples']))} resamples, fixed seed)", source)
    c.says(
        f"reached a micro Dice of {f(ensemble['celo2'])} (Celo2) and {f(ensemble['adamw'])} (AdamW). "
        rf"The difference of ${s(difference)}$ has a bootstrap 95\% interval of "
        rf"$[{s(float(boot['lo']))}, {s(float(boot['hi']))}]$, which reaches zero",
        source,
    )
    c.holds(float(boot["lo"]) < 0 < float(boot["hi"]) < 0.0001, "the bootstrap interval touches zero", source)
    gain = {arm: ensemble[arm] - single[arm] for arm in ARMS}
    c.says(
        f"raised the micro Dice by {f(gain['celo2'])} for Celo2 and by {f(gain['adamw'])} for AdamW, "
        f"about three times the {f(single['adamw'] - single['celo2'])} between the single models",
        rel(REPORT / "per_fold.csv"),
    )
    test_gap = single["adamw"] - single["celo2"]
    c.holds(
        all(2.5 <= gain[arm] / test_gap <= 3.5 for arm in ARMS),
        "the gain from ensembling is about three times the difference between the optimizers",
        rel(REPORT / "per_fold.csv"),
    )


# ------------------------------------------------------------------------------------------------- data


def check_data(c: Checks) -> None:
    c.section = "data"
    source = rel(MANIFEST)
    m, cfg = manifest(), config()
    counts, params = m["counts"], m["params"]
    pool, test, folds = set(m["pool"]), set(m["test"]), [set(fold) for fold in m["folds"]]

    c.says(rf"The test set is the whole of COCO \texttt{{val2017}} ({n(len(test))} images)", source)
    c.says(rf"a single evaluation on {n(len(test))} held-out images", source)
    c.says(rf"{n(params['pool_size'])} of the {n(counts['train2017_images'])} images of \texttt{{train2017}}", source)
    c.says(rf"a {n(params['pool_size'])}-image subset", source)
    c.says(rf"covered by people ({params['median_person_fraction'] * 100:.2f}\%)", source)

    # The article names the three kinds of link between photographs and leaves their thresholds to the
    # published protocol. What is checked here is that the split was built with the thresholds of the
    # configuration, and that the split has the properties the article states in words.
    shared = ("pool_size", "pool_seed", "n_folds", "phash_max_distance", "feature_min_cosine")
    c.holds(
        all(cfg["data"][key] == params[key] for key in (*shared, "flickr_max_id_gap", "flickr_min_cosine")),
        "the manifest was built with the values of the configuration",
        rel(CONFIG),
    )

    # The pool after the images linked to a test image were removed, and its folds.
    c.says(
        f"The {counts['dropped_test_duplicates']} pool images linked to a test image, directly or through other "
        f"images, were removed, which left {n(len(pool))} images",
        source,
    )
    c.holds(
        len(m["dropped_test_duplicates"]) == counts["dropped_test_duplicates"]
        and counts["pool_before_drop"] - counts["dropped_test_duplicates"] == len(pool) == counts["pool"],
        "pool = images drawn - images linked to a test image",
        source,
    )
    c.holds(not pool & test, "no image is in the pool and in the test set", source)
    c.holds(
        sum(len(fold) for fold in folds) == len(pool) and set().union(*folds) == pool,
        "the five folds are disjoint and cover the pool",
        source,
    )
    fold_of = {image: k for k, fold in enumerate(folds) for image in fold}
    c.holds(
        all(len({fold_of[image] for image in members}) == 1 for members in m["groups"].values()),
        "linked pool images are in one fold: no group is split across folds",
        source,
    )
    person_free = {fold["none"] for fold in counts["per_fold"]}
    c.holds(len(person_free) == 1, "every fold has the same number of person-free images", source)
    c.says(
        f"Each fold has {n(min(map(len, folds)))} to {n(max(map(len, folds)))} images, "
        f"{n(person_free.pop())} of them without a person",
        source,
    )
    c.says(
        rf"to the {counts['test_bins']['none'] / len(test) * 100:.0f}\% of the test images that contain no person",
        source,
    )

    n_folds = params["n_folds"]
    c.holds((n_folds - 2) / (n_folds - 1) == 0.75, "two training sets share three quarters of their images", source)
    c.says("share three quarters of their training images pairwise", source)


def check_availability(c: Checks) -> None:
    c.section = "data and code availability"
    sha256 = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    c.says(rf"\texttt{{{sha256[:12]}...}}", f"SHA-256 of {rel(MANIFEST)}")
    pin = re.search(r"celo2\.git@([0-9a-f]{40})", (REPO / "pyproject.toml").read_text())
    c.holds(pin is not None, "pyproject.toml pins the Celo2 code to a commit", "pyproject.toml")
    if pin:
        c.says(rf"(commit \texttt{{{pin.group(1)[:7]}}}", "pyproject.toml")
    tags = subprocess.run(
        ["git", "tag", "--list", "protocol-v1"], cwd=REPO, capture_output=True, text=True, check=False
    )
    c.holds(tags.stdout.strip() == "protocol-v1", "the tag protocol-v1 exists in the repository", "git tag")
    c.says(r"tag \texttt{protocol-v1}", "git tag")


# --------------------------------------------------------------------------------- model and optimizers


def check_model_and_optimizers(c: Checks) -> None:
    c.section = "model and optimizers"
    cfg, sizes = config(), model_sizes()
    c.says(
        f"The model has {n(sizes['total'])} trainable parameters: {n(sizes['encoder'])} in the pretrained "
        f"encoder and {n(sizes['total'] - sizes['encoder'])} in the decoder and the head",
        "segstudy.model.init_variables",
    )
    c.says(f"which here are the {sizes['kernels']} convolution kernels", "segstudy.model.init_variables")
    c.holds(
        sizes["kernels"] == sizes["convolution_kernels"],
        "every tensor with two axes or more is a convolution kernel (four axes)",
        "segstudy.model.init_variables",
    )
    c.says(
        f"{n(sizes['vector_parameters'])} parameters in {sizes['vectors']} tensors) are updated by AdamW with "
        rf"$\beta = ({segstudy.optim.celo2.BETAS_1D[0]}, {segstudy.optim.celo2.BETAS_1D[1]})$",
        "segstudy.model.init_variables and segstudy.optim.celo2.BETAS_1D",
    )

    # The schedule and the settings both optimizers share.
    train = cfg["train"]
    warmup = round(train["warmup_frac"] * train["max_steps"])  # as in segstudy.optim.schedule.make_schedule
    c.says(
        rf"$T = {n(train['max_steps']).replace(',', '{,}')}$ steps and a warm-up of $W = {warmup}$ steps "
        rf"({train['warmup_frac'] * 100:.0f}\%)",
        rel(CONFIG),
    )
    decay = {cfg[f"optim.{arm}"]["weight_decay"] for arm in ARMS}
    c.holds(len(decay) == 1, "both optimizers use the same weight decay", rel(CONFIG))
    c.says(rf"decoupled weight decay $\lambda = {decay.pop()}$", rel(CONFIG))
    c.holds(cfg["optim.celo2"]["mult_1d"] == 1.0, "one-axis parameters follow the same schedule", rel(CONFIG))
    c.says(f"its probability is at least {train['threshold']}", rel(CONFIG))

    beta1, beta2 = segstudy.optim.adamw.BETAS
    exponent = round(math.log10(segstudy.optim.adamw.EPS))
    c.says(rf"$\beta_1 = {beta1}$, $\beta_2 = {beta2}$ and $\epsilon = 10^{{{exponent}}}$", "segstudy.optim.adamw")

    # Celo2: the defaults of the authors' code, which the study does not override.
    source = "celo2_optax.Celo2Transformation (defaults)"
    default = {
        name: parameter.default
        for name, parameter in inspect.signature(celo2_optax.Celo2Transformation.__init__).parameters.items()
    }
    c.holds(
        "scale_by_celo2(theta, orthogonalize=True)" in inspect.getsource(segstudy.optim.celo2.build_celo2),
        "the study calls Celo2 with the authors' defaults and orthogonalization on",
        "segstudy.optim.celo2.build_celo2",
    )
    momentum, second_moment = default["initial_momentum_decays"], default["initial_rms_decays"]
    c.says(
        f"momentum accumulators with decay rates {momentum[0]}, {momentum[1]} and {momentum[2]}, a second-moment "
        f"accumulator with decay rate {second_moment[0]}",
        source,
    )
    c.says(f"there are {celo2_features()} features per entry", "shapes of the first layer of the Celo2 network")
    c.holds(default["mlp_activation"] == "relu", "the Celo2 network uses ReLU", source)
    c.says(
        f"({WORDS[default['ff_hidden_layers']]} hidden layers of {WORDS[default['ff_hidden_size']]} units, ReLU)",
        source,
    )
    c.says(rf"\operatorname{{NS}}_{default['ns_iters']}", source)
    c.says(f"denotes {WORDS[default['ns_iters']]} Newton--Schulz iterations", source)
    a, b, coefficient_c = default["ns_coeffs"]
    c.says(f"$(a, b, c) = ({f(a)}, {f(b)}, {f(coefficient_c)})$", source)
    c.says(rf"$\epsilon = 10^{{{round(math.log10(default['ns_eps']))}}}$ here as well", source)
    c.holds(
        default["rmsmult"] == 1.0 and default["exp_mult"] == 0.0 and default["normalize_output"] is True,
        "the multiplier of the update is one and the update is normalized to a root mean square of one",
        source,
    )


# ------------------------------------------------------------------- preprocessing and model details


def check_preprocessing_and_model(c: Checks) -> None:
    c.section = "preprocessing and model details"
    size = config()["data"]["image_size"]
    square = rf"${size} \times {size}$"
    c.says(f"The long side of an image is resized to {size} pixels with area averaging", rel(CONFIG))
    c.says(f"the image is padded to {square}; padded pixels are ignored", rel(CONFIG))
    c.says(f"pixels are counted at {square}", rel(CONFIG))
    c.says(f"a step of this model at {square} is dominated", rel(CONFIG))
    c.says(f"Metrics are computed at {square}", rel(CONFIG))

    source = "segstudy.data.augment"
    low, high = segstudy.data.augment.SCALE_RANGE
    brightness, contrast = segstudy.data.augment.BRIGHTNESS, segstudy.data.augment.CONTRAST
    c.says(f"rescaling by a factor between {low} and {high} followed by a random {square} crop", source)
    c.says(f"placed at random on a {square} canvas whose other pixels are ignored", source)
    c.says(
        rf"a brightness shift of up to $\pm {brightness}$ of the intensity range and a contrast factor between "
        f"{1 - contrast:.1f} and {1 + contrast:.1f}",
        source,
    )

    channels = segstudy.model.DECODER_CHANNELS
    c.says(
        f"The decoder has {WORDS[len(channels)]} blocks of {', '.join(map(str, channels[:-1]))} and {channels[-1]} "
        "channels",
        "segstudy.model.DECODER_CHANNELS",
    )
    decoder_kernels = [leaf.shape for leaf in jax.tree.leaves(parameters()["decoder"]) if leaf.ndim == 4]
    c.holds(
        len(decoder_kernels) == 2 * len(channels) and all(shape[:2] == (3, 3) for shape in decoder_kernels),
        "every decoder block has two 3 x 3 convolutions",
        "segstudy.model.init_variables",
    )
    c.says(r"applies two $3 \times 3$ convolutions", "segstudy.model.init_variables")
    head_kernels = [leaf.shape for leaf in jax.tree.leaves(parameters()["segmentation_head"]) if leaf.ndim == 4]
    c.holds(
        head_kernels == [(3, 3, channels[-1], 1)],
        f"the head is one 3 x 3 convolution from {channels[-1]} channels to one logit",
        "segstudy.model.init_variables",
    )
    c.says(
        rf"A $3 \times 3$ convolution maps the {channels[-1]} channels to one logit per pixel",
        "segstudy.model.init_variables",
    )
    c.holds(model_sizes()["float32"] == 1, "every parameter is a 32-bit floating-point number", "segstudy.model")
    c.says("32-bit floating point", "segstudy.model.init_variables")

    # The Flax model against the PyTorch one: the tolerance of the parity test, and the record that it passed.
    c.recorded(REPO / "tests" / "parity" / "test_parity.py", ".max()) <= 1e-4")
    for size_tested in (512, 768):
        c.recorded(PC_CHECKS, f"test_flax_matches_smp[{size_tested}]` | passed")
    c.says(r"the outputs of the two implementations in inference mode differ by at most $10^{-4}$", rel(PC_CHECKS))

    # The fold ensemble: probability maps stored as bytes, the mean thresholded at one half.
    c.recorded(REPO / "src" / "segstudy" / "train.py", "jax.nn.sigmoid(logits[..., 0]) * 255.0).astype(jnp.uint8)")
    c.recorded(REPO / "src" / "segstudy" / "stages.py", "ENSEMBLE_THRESHOLD_U8 = math.ceil(0.5 * 255)")
    c.says("stored with 8 bits, and thresholds the mean at one half", "src/segstudy/stages.py")


# --------------------------------------------------------------------------------------------- equations


def check_equations(c: Checks) -> None:
    """Eq. (1) and (2) as printed, written out in NumPy, against the functions the runs were trained with.

    The printed equation is pinned to the formula tested here by a ``says`` check of its LaTeX source.
    """
    c.section = "equations"
    cfg = config()

    # Eq. (1), the loss, on random logits and labels of which a tenth are ignored (label 255).
    rng = np.random.default_rng(0)
    logits = rng.normal(0.0, 3.0, size=(2, 64, 64)).astype(np.float32)
    labels = rng.choice([0, 1, segstudy.losses.IGNORE], p=[0.6, 0.3, 0.1], size=logits.shape)
    keep = labels != segstudy.losses.IGNORE
    p = 1.0 / (1.0 + np.exp(-logits[keep].astype(np.float64)))
    y = (labels[keep] == 1).astype(np.float64)
    cross_entropy = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    printed = cross_entropy + 1 - (2 * np.sum(p * y) + 1) / (np.sum(p) + np.sum(y) + 1)
    coded = float(segstudy.losses.dice_bce(logits, labels, cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"]))
    c.holds(
        math.isclose(printed, coded, rel_tol=1e-5),
        f"eq. (1) gives the value of the loss function of the runs ({printed:.6f} against {coded:.6f})",
        "segstudy.losses.dice_bce",
    )
    c.says(
        r"\mathcal{L} = -\frac{1}{n} \sum_i \bigl[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \bigr] \\ "
        r"+ 1 - \frac{2 \sum_i p_i y_i + 1}{\sum_i p_i + \sum_i y_i + 1} .",
        "segstudy.losses.dice_bce",
    )
    c.says(r"$y_i \in \{0, 1\}$ the label of pixel $i$", "segstudy.losses.dice_bce")

    # Eq. (2), the learning rate at every step of a run, for a peak learning rate of one.
    train = cfg["train"]
    total = train["max_steps"]
    warmup = round(train["warmup_frac"] * total)
    t = np.arange(total + 1)
    printed_rate = np.where(t < warmup, t / warmup, 0.5 * (1 + np.cos(np.pi * (t - warmup) / (total - warmup))))
    coded_rate = np.asarray(make_schedule(1.0, total, train["warmup_frac"])(t))
    c.holds(
        bool(np.allclose(printed_rate, coded_rate, atol=1e-6)),
        "eq. (2) gives the learning rate of the schedule of the runs at every step",
        "segstudy.optim.schedule.make_schedule",
    )
    c.says(
        r"\eta \, t / W, & t < W, \\[2pt] "
        r"\dfrac{\eta}{2} \Bigl( 1 + \cos \dfrac{\pi (t - W)}{T - W} \Bigr), & W \le t \le T.",
        "segstudy.optim.schedule.make_schedule",
    )


# ------------------------------------------------------------------- the Celo2 paper and the machine


def check_literature_and_hardware(c: Checks) -> None:
    """Numbers that are not results of the study: what other papers report, and the machine that was used.

    The project's notes record each of them with the source it was read in. This check cannot reread the
    source; it makes sure that the article still says what the notes say.
    """
    c.section = "numbers from other papers, and the machine"
    times, dash = chr(0xD7), chr(0x2013)  # the multiplication sign and the en dash, as the notes write them
    c.recorded(RESEARCH, "Cost: 4.5 GPU-hours on one L40S")
    c.says("meta-trained in 4.5 GPU-hours on four small image-classification tasks", rel(RESEARCH))
    c.recorded(RESEARCH, "GPT-3 XL 1.3B on FineWeb")
    c.says("language models with up to 1.3~billion parameters", rel(RESEARCH))
    c.recorded(
        RESEARCH, f"4 image-classification MLP tasks: MNIST, Fashion-MNIST, CIFAR-10 and SVHN, resized to 8{times}8"
    )
    c.says(r"four multilayer-perceptron classifiers of $8 \times 8$ images", rel(RESEARCH))
    c.recorded(RESEARCH, "Celo2 learning rate: 7 log-spaced values in [1e-5, 1e-3]")
    c.says(r"searched the learning rate over $[10^{-5}, 10^{-3}]$", rel(RESEARCH))
    c.recorded(RESEARCH, f"About 1.3{times} Adam's runtime")
    c.says("report about 1.3 times the run time of Adam", rel(RESEARCH))
    c.recorded(RESEARCH, "2 hidden layers of width 8")
    c.says("a multilayer perceptron with two hidden layers of eight units", rel(RESEARCH))
    c.recorded(RESEARCH, f"matches AdamW's update RMS (about 0.2{dash}0.4)")
    c.says(r"Liu \emph{et al.}~\cite{liu2025muon} report a similar range for AdamW", rel(RESEARCH))

    c.recorded(LITERATURE, "about four thousand TPU-months")
    c.says("meta-trained with about four thousand TPU-months of compute", rel(LITERATURE))
    c.recorded(LITERATURE, "fifteen optimizers on eight problems")
    c.says("compared fifteen optimizers on eight problems", rel(LITERATURE))

    c.recorded(MACHINE, "NVIDIA GeForce RTX 5070 (12 GB)")
    c.says("one NVIDIA GeForce RTX~5070 with 12~GB of memory", rel(MACHINE))
    c.says("Cost of the four optimizers on one RTX 5070", rel(MACHINE))


# ---------------------------------------------------------------------------------------------- protocol


def check_protocol(c: Checks) -> None:
    c.section = "protocol and implementation"
    cfg, m = config(), manifest()
    train = cfg["train"]
    grid = ", ".join(lr_tex(lr) for lr in cfg["screen"]["lrs"])
    c.says(rf"$\eta \in \{{{grid}\}}$", rel(CONFIG))
    c.holds(cfg["screen"]["max_extensions"] == 2, "the grid is extended at most twice per side", rel(CONFIG))
    c.says("at most twice per side", rel(CONFIG))

    training_images = len(m["pool"]) - np.mean([len(fold) for fold in m["folds"]])
    epochs = train["max_steps"] * train["batch_size"] / training_images
    c.says(
        f"(about {n(round(training_images, -1))} images). A run has {n(train['max_steps'])} steps with a batch "
        f"of {train['batch_size']} images, which is about {epochs:.1f} epochs",
        f"{rel(CONFIG)} and {rel(MANIFEST)}",
    )
    c.says(f"scored every {n(train['eval_every'])} steps", rel(CONFIG))
    validations = train["max_steps"] // train["eval_every"]
    c.says(f"highest validation micro Dice of the {WORDS[validations]} is kept", rel(CONFIG))
    c.says(f"includes compilation, the {WORDS[validations]} validations", rel(CONFIG))
    c.says(f"at the end of a {n(train['max_steps'])}-step schedule", rel(CONFIG))
    c.says(f"run of {n(train['max_steps'])} steps with {WORDS[validations]} validations", rel(CONFIG))
    c.says(f"averaged over the {n(train['eval_every'])} steps before each validation", rel(CONFIG))

    # The statistics: five folds, 95% intervals.
    n_folds = cfg["data"]["n_folds"]
    c.says(rf"$k = 0, \dots, {n_folds - 1}$", rel(CONFIG))
    confidence = inspect.signature(paired_fold_difference).parameters["confidence"].default
    c.says(
        rf"\bar{{d}} \pm t_{{{(1 + confidence) / 2:.3f},\,{n_folds - 1}}} \, \frac{{s_d}}{{\sqrt{{{n_folds}}}}}",
        f"{rel(CONFIG)} and segstudy.stats",
    )
    c.says(f"(training on folds 1--{n_folds - 1}, validating on fold~0)", rel(CONFIG))
    bootstrap = float(read_csv(REPORT / "bootstrap.csv")[0]["confidence"])
    c.holds(confidence == bootstrap == 0.95, "both intervals have a confidence of 95%", "segstudy.stats")
    c.says(rf"its standard deviation $s_d$ and the {confidence * 100:.0f}\% interval", "segstudy.stats")
    c.says(
        rf"with a {bootstrap * 100:.0f}\% percentile interval from a paired bootstrap", rel(REPORT / "bootstrap.csv")
    )
    c.says(rf"with paired bootstrap {bootstrap * 100:.0f}\% intervals (exploratory)", rel(REPORT / "bootstrap.csv"))
    c.holds(
        cfg["loss"]["bce_weight"] == cfg["loss"]["dice_weight"] == 1.0,
        "the loss is the plain sum of the cross-entropy and the Dice loss",
        rel(CONFIG),
    )

    def major_minor(package: str) -> str:
        return ".".join(importlib.metadata.version(package).split(".")[:2])

    c.says(f"JAX~{major_minor('jax')}~", "installed version of jax")
    c.says(f"Optax~{importlib.metadata.version('optax')}~", "installed version of optax")
    bench = inspect.signature(segstudy.bench.bench).parameters
    c.says(
        f"{bench['n_steps'].default} times after {bench['n_warmup'].default} warm-up calls",
        "defaults of segstudy.bench.bench",
    )
    c.says(f"Update: {bench['n_steps'].default} calls of the compiled update function", "segstudy.bench.bench")


# --------------------------------------------------------------------------------- learning-rate screen


def check_screen(c: Checks) -> None:
    c.section = "learning-rate screen"
    source = rel(DATA / "training_runs.csv")
    scores, best, grid = screen(), best_lr(), config()["screen"]["lrs"]
    runs = {arm: len(scores[arm]) for arm in FOUR}

    screen_folds = {r["fold"] for r in training_runs() if r["stage"] == "screen"}
    c.holds(screen_folds == {"0"}, "every run of the screen validated on fold 0", source)
    c.says("Each optimizer was trained on fold~0", source)
    c.says("Learning-rate screen on fold~0", source)
    c.says("best validation micro Dice on fold 0 (selected value in bold)", source)
    c.says("The validation score of fold 0 selected the learning rates", source)
    c.says("The validation score of fold~0 selected the learning rates", source)
    c.says(f"All {sum(runs.values())} runs of the screens finished without a non-finite loss", source)
    c.holds(
        all(math.isfinite(score) for arm in FOUR for score in scores[arm].values()),
        "every run of the screen has a finite best validation score",
        source,
    )
    c.says(
        f"The learned optimizers therefore received {WORDS[runs['celo2']]} runs each and AdamW {WORDS[runs['adamw']]}",
        source,
    )
    c.holds(runs[ELO] == runs["celo2"], "the two learned optimizers received the same number of screen runs", source)
    c.says(f"trained without divergence at all {WORDS[runs['celo2']]} learning rates tried", source)
    c.says(f"The {len(training_runs())} training runs of the study", source)

    c.says(rf"The best learning rate of AdamW, ${lr_tex(best['adamw'])}$, lay inside the grid", source)
    c.holds(min(grid) < best["adamw"] < max(grid), "the best learning rate of AdamW is inside the grid", source)
    c.says(rf"at its lower edge, ${lr_tex(best['celo2'])}$, so", source)
    c.holds(best["celo2"] == min(grid), "the best learning rate of Celo2 is the lowest of the grid", source)
    added = sorted(set(scores["celo2"]) - set(grid))
    c.holds(
        len(added) == 1
        and set(scores["adamw"]) == set(grid)
        and all(set(scores[arm]) == set(scores["celo2"]) for arm in (ELO, QUANT)),
        "one value was added, for the three learned optimizers only",
        source,
    )
    c.holds(
        best[ELO] == best[QUANT] == best["celo2"],
        "the three learned optimizers have the same best learning rate",
        source,
    )
    c.holds(
        all(scores[arm][added[0]] < scores[arm][best[arm]] for arm in ("celo2", ELO, QUANT)),
        "the added learning rate scored lower for the three learned optimizers",
        source,
    )
    c.says(
        rf"so ${lr_tex(added[0])}$ was added for each; it scored lower every time, and ${lr_tex(best['celo2'])}$ "
        "was kept",
        source,
    )

    ratio = best["adamw"] / best["celo2"]
    c.holds(math.isclose(ratio, 10), "the best learning rate of Celo2 is ten times smaller", source)
    c.says("their best learning rate was ten times smaller than that of AdamW", source)  # abstract
    c.says("Their best learning rate is one decade below that of AdamW", source)  # results
    c.says("The best learning rate of Celo2 was ten times smaller than that of AdamW", source)  # discussion
    c.says(
        "its effective strength on the convolution kernels was ten times smaller for the learned optimizers "
        "than for AdamW",
        source,
    )
    c.says("needed a learning rate ten times smaller than AdamW", source)  # conclusion

    # Above its best learning rate the score of Celo2 falls at every step of the grid.
    above = [scores["celo2"][lr] for lr in sorted(scores["celo2"]) if lr >= best["celo2"]]
    c.holds(all(a > b for a, b in itertools.pairwise(above)), "the score of Celo2 fell steadily", source)
    highest = max(scores["celo2"])
    c.says(
        rf"from {f(scores['celo2'][best['celo2']])} at ${lr_tex(best['celo2'])}$ to "
        rf"{f(scores['celo2'][highest])} at ${lr_tex(highest)}$",
        source,
    )
    decades = math.log10(highest / min(scores["celo2"]))
    c.says(f"without a non-finite loss over a range of {decades:.1f} decades of learning rate", source)  # introduction
    c.says(f"over {decades:.1f} decades of learning rate, without a non-finite loss", source)  # discussion

    def cost_of_a_step(arm: str) -> tuple[float, float]:
        """Dice lost with the next lower and the next higher learning rate than the best one."""
        lrs = sorted(scores[arm])
        i = lrs.index(best[arm])
        top = scores[arm][best[arm]]
        return top - scores[arm][lrs[i - 1]], top - scores[arm][lrs[i + 1]]

    (c_low, c_high), (a_low, a_high) = cost_of_a_step("celo2"), cost_of_a_step("adamw")
    c.says(f"cost it {f(c_low, 3)} and {f(c_high, 3)} Dice, against {f(a_low, 3)} and {f(a_high, 3)} for AdamW", source)
    c.holds(c_low > a_low and c_high > a_high, "around its optimum Celo2 was the more sensitive", source)

    # The fold-0 runs of the screen are the fold-0 runs of the cross-validation.
    c.holds(
        all(fold_runs()[arm][0]["stage"] == "screen" and float(fold_runs()[arm][0]["lr"]) == best[arm] for arm in ARMS),
        "the fold-0 run of the cross-validation is the screen run with the selected learning rate",
        rel(REPORT / "cv_validation.csv"),
    )


# ------------------------------------------------------------------------------------------- convergence


def check_convergence(c: Checks) -> None:
    c.section = "convergence"
    source = rel(OUT / "convergence.csv")
    rows = read_csv(OUT / "convergence.csv")
    steps = [int(r["step"]) for r in rows]
    gap = {int(r["step"]): float(r["diff_mean"]) for r in rows}  # Celo2 minus AdamW, mean over folds
    ahead = {int(r["step"]): int(r["folds_celo2_ahead"]) for r in rows}  # folds with Celo2 strictly ahead
    max_steps = steps[-1]

    # Celo2 has the higher mean up to some step, AdamW after it.
    last_lead = max(step for step in steps if gap[step] > 0)
    lead = [step for step in steps if step <= last_lead]
    c.holds(all(gap[step] > 0 for step in lead), "Celo2 had the higher mean at every validation of its lead", source)
    c.says(f"first {WORDS[len(lead)]} validations, up to step {n(last_lead)}", source)
    c.holds(len(lead) > len(steps) / 2, "Celo2 was ahead on the validation folds for most of training", source)

    first, second = sorted(sorted(steps, key=lambda step: -gap[step])[:2])
    c.says(
        f"largest at steps {n(first)} and {n(second)} ({f(gap[first], 3)} and {f(gap[second], 3)}), with Celo2 "
        f"ahead on all {WORDS[ahead[first]]} folds",
        source,
    )
    c.holds(ahead[first] == ahead[second] == 5, "Celo2 was ahead on all five folds at both steps", source)
    closing = steps[steps.index(last_lead) - 1]
    c.says(
        f"it was {f(gap[closing])} at step {n(closing)}, still with Celo2 ahead on all {WORDS[ahead[closing]]} folds",
        source,
    )
    c.says(f"and from step {n(last_lead)} on the two means differed by at most 0.001", source)
    c.holds(all(abs(gap[step]) <= 0.001 for step in steps if step >= last_lead), "at most 0.001 from there on", source)

    # At the last two validations: no ties, so "Celo2 ahead on one fold" means "AdamW ahead on four".
    history: dict[tuple[str, int], dict[int, float]] = {}
    for r in read_csv(DATA / "validation_history.csv"):
        history.setdefault((r["arm"], int(r["step"])), {})[int(r["fold"])] = float(r["val_dice_micro"])
    for step in steps[-2:]:
        adamw_ahead = sum(history[("adamw", step)][k] > history[("celo2", step)][k] for k in range(5))
        c.holds(adamw_ahead == 4, f"AdamW was ahead on four folds at step {step}", rel(DATA / "validation_history.csv"))
    c.says("At the last two validations AdamW was ahead on four folds", rel(DATA / "validation_history.csv"))

    # The first validation at which a run reaches a target score.
    source = rel(OUT / "steps_to_target.csv")
    reached = {
        (float(r["target"]), r["arm"]): [int(r[f"fold{k}"]) for k in range(5)]
        for r in read_csv(OUT / "steps_to_target.csv")
    }
    celo2, adamw = reached[(0.85, "celo2")], reached[(0.85, "adamw")]
    earlier = sorted({a - b for a, b in zip(adamw, celo2, strict=True)})
    c.holds(
        len(set(celo2)) == 2 and len(set(adamw)) == 2 and len(earlier) == 2,
        "two values each for the step at which the target is reached, and for the lead of Celo2",
        source,
    )
    c.says(
        f"at least 0.85 was that of step {n(min(celo2))} or {n(max(celo2))} for Celo2 and that of step "
        f"{n(min(adamw))} or {n(max(adamw))} for AdamW; in every fold Celo2 reached it one or two validations "
        f"({n(earlier[0])} or {n(earlier[1])} steps) earlier",
        source,
    )
    c.holds(
        list(earlier) == [config()["train"]["eval_every"], 2 * config()["train"]["eval_every"]],
        "the lead of Celo2 to a Dice of 0.85 is one or two validations",
        source,
    )
    c.says("reached a Dice of 0.85 one or two validations earlier", source)
    celo2, adamw = reached[(0.86, "celo2")], reached[(0.86, "adamw")]
    order = Counter(np.sign(np.array(adamw) - np.array(celo2)).tolist())  # +1: Celo2 earlier, -1: AdamW earlier
    c.says(
        f"For a target of 0.86 the order was mixed: Celo2 was earlier on {WORDS[order[1]]} folds, AdamW on "
        f"{WORDS[order[-1]]}, and {WORDS[order[0]]} were tied",
        source,
    )

    # Discussion: where the lead of Celo2 exceeds 0.01.
    clear = [step for step in steps if gap[step] > 0.01]
    c.holds(
        clear == [step for step in steps if clear[0] <= step <= clear[-1]], "the lead above 0.01 is one span", source
    )
    c.says(
        f"Celo2 had the higher mean validation Dice until step {n(last_lead)}, by more than 0.01 between steps "
        f"{n(clear[0])} and {n(clear[-1])}",
        source,
    )

    # Training loss per window of 1,250 steps.
    source = rel(OUT / "training_dynamics.csv")
    loss = [r for r in read_csv(OUT / "training_dynamics.csv") if r["quantity"] == "loss"]
    windows = [r for r in loss if int(r["last_step"]) - int(r["first_step"]) < max_steps - 1]
    higher = [r for r in windows if int(r["folds_celo2_lower"]) == 0]  # Celo2's loss is the higher one on every fold
    lower = [r for r in windows if int(r["folds_celo2_lower"]) == 5]
    c.holds(
        higher == windows[: len(higher)] and lower == windows[-len(lower) :],
        "Celo2's loss is the higher one on every fold at first and the lower one on every fold at the end",
        source,
    )
    c.says(
        f"During the first {n(int(higher[-1]['last_step']))} steps the loss of Celo2 was the higher one on every "
        f"fold ({f(float(windows[0]['celo2_mean']), 3)} against {f(float(windows[0]['adamw_mean']), 3)} over the "
        f"first {n(int(windows[0]['last_step']))} steps)",
        source,
    )
    c.says(
        f"From step {n(int(lower[0]['first_step']))} on it was the lower one on every fold, and over the last "
        f"{n(int(windows[-1]['last_step']) - int(windows[-1]['first_step']) + 1)} steps it averaged "
        f"{f(float(windows[-1]['celo2_mean']))} against {f(float(windows[-1]['adamw_mean']))} for AdamW",
        source,
    )

    # Which of the ten checkpoints was the best one.
    source = rel(DATA / "training_runs.csv")
    eval_every = config()["train"]["eval_every"]
    best_step = {arm: Counter(int(r["best_step"]) for r in fold_runs()[arm]) for arm in ARMS}
    c.says(
        f"The best checkpoint of Celo2 was the last one on {WORDS[best_step['celo2'][max_steps]]} folds; that of "
        f"AdamW was the last one on {WORDS[best_step['adamw'][max_steps]]} folds and the one before it on "
        f"{WORDS[best_step['adamw'][max_steps - eval_every]]}",
        source,
    )
    c.holds(
        all(sum(best_step[arm][step] for step in (max_steps, max_steps - eval_every)) == 5 for arm in ARMS),
        "every best checkpoint is one of the last two",
        source,
    )


# -------------------------------------------------------------------------------------------------- cost


def check_cost(c: Checks) -> None:
    c.section = "cost"
    source = rel(DATA / "bench.csv")
    rows = read_csv(DATA / "bench.csv")
    bench = {r["arm"]: {key: float(value) for key, value in r.items() if key not in ("arm", "run_id")} for r in rows}
    c.holds(
        set(bench) == set(FOUR) and len({r["run_id"] for r in rows}) == 1,
        "the four optimizers were measured in one benchmark job",
        source,
    )
    celo2, adamw, elo, quant = bench["celo2"], bench["adamw"], bench[ELO], bench[QUANT]
    sizes = model_sizes()
    parameters_mib = sizes["total"] * 4 / 2**20  # 32-bit floating point
    ratio = celo2["update_ms_mean"] / adamw["update_ms_mean"]
    ratio_elo = elo["update_ms_mean"] / adamw["update_ms_mean"]
    ratio_quant = quant["update_ms_mean"] / adamw["update_ms_mean"]

    def ms(arm: dict) -> str:
        return rf"${f(arm['update_ms_mean'], 1)} \pm {f(arm['update_ms_sd'], 1)}$~ms"

    c.says(
        rf"One update of the {sizes['total'] / 1e6:.1f}~million parameters took {ms(celo2)} with Celo2, {ms(elo)} "
        rf"with ELO-Celo2, {ms(quant)} with Quant-ELO-Celo2 and {ms(adamw)} with AdamW, ratios of {ratio:.0f}, "
        rf"{ratio_elo:.0f} and {ratio_quant:.0f} to AdamW",
        source,
    )
    extra_update = quant["update_ms_mean"] - elo["update_ms_mean"]
    times_elo = quant["update_ms_mean"] / elo["update_ms_mean"]
    c.says(
        rf"it adds {extra_update:.0f}~ms to an update, which is then {times_elo:.1f} "
        "times that of ELO-Celo2",
        source,
    )
    c.says(  # discussion
        rf"the simulated circuit made an update {times_elo:.1f} times as expensive",
        source,
    )
    c.says(
        f"({f(celo2['opt_state_mib'], 1)} against {f(adamw['opt_state_mib'], 1)}~MiB, that is "
        f"{f(celo2['opt_state_mib'] / parameters_mib, 1)} and {f(adamw['opt_state_mib'] / parameters_mib, 1)} "
        "times the memory of the parameters)",
        source,
    )
    c.holds(
        round(celo2["opt_state_mib"] / adamw["opt_state_mib"], 1) == 2.0, "the state of Celo2 is twice as large", source
    )
    c.holds(
        elo["opt_state_mib"] == quant["opt_state_mib"] == celo2["opt_state_mib"],
        "the three learned optimizers have the same state",
        source,
    )
    c.says("The optimizer state of the three learned optimizers has the same size, twice that of", source)
    c.says(
        "the peak memory of their update is "
        + ", ".join(f(arm["peak_mem_mib"] / adamw["peak_mem_mib"], 1) for arm in (celo2, elo))
        + f" and {f(quant['peak_mem_mib'] / adamw['peak_mem_mib'], 1)} times as large",
        source,
    )
    c.says(f"The parameters occupy {f(parameters_mib, 1)}~MiB", "segstudy.model.init_variables")

    # The two earlier benchmark jobs are quoted as a measure of repeatability: 2026-11-08 (Celo2 and AdamW only)
    # and 2026-11-16 (three optimizers). Both are recorded in the decision register.
    earlier = (76.813, 83.060)  # Celo2's update in ms: MLflow runs a0c083ae (D42) and d2951e82 (D47)
    c.recorded(DECISIONS, "76.813 ms for Celo2 and 2.005 ms for AdamW")
    c.recorded(DECISIONS, "83.060 ms for Celo2")
    lower = [(1 - value / celo2["update_ms_mean"]) * 100 for value in earlier]
    c.says(
        rf"gave {f(earlier[0], 1)} and {f(earlier[1], 1)}~ms for the Celo2 update, {lower[0]:.0f}\% and "
        rf"{lower[1]:.0f}\% less",
        rel(DECISIONS),
    )

    source = rel(DATA / "training_runs.csv")
    minutes = durations()
    stats = {arm: mean_sd(minutes[arm]) for arm in FOUR}
    longer = longer_percent()
    longer_elo = (stats[ELO][0] / stats["adamw"][0] - 1) * 100
    longer_quant = (stats[QUANT][0] / stats["adamw"][0] - 1) * 100
    steps = config()["train"]["max_steps"]
    extra_ms = {arm: (stats[arm][0] - stats["adamw"][0]) * 60_000 / steps for arm in ("celo2", ELO, QUANT)}
    hours = sum(m.sum() for m in minutes.values()) / 60
    three = rf"{longer:.1f}\%, {longer_elo:.1f}\% and {longer_quant:.1f}\%"

    def run(arm: str) -> str:
        return rf"${f(stats[arm][0], 1)} \pm {f(stats[arm][1], 1)}$~min"

    c.says(
        f"a Celo2 run took {run('celo2')}, an ELO-Celo2 run {run(ELO)}, a Quant-ELO-Celo2 run {run(QUANT)} and an "
        f"AdamW run {run('adamw')}, that is {three} more, or {extra_ms['celo2']:.0f}, {extra_ms[ELO]:.0f} and "
        f"{extra_ms[QUANT]:.0f}~ms per step. The {len(training_runs())} training runs of the study took "
        f"{hours:.1f}~GPU-hours",
        source,
    )
    c.says(f"and they made a training run {three} longer", source)  # abstract
    c.says(f"and cost {three} more wall-clock time", source)  # introduction
    c.says(rf"at {longer_quant:.1f}\% more time per run than AdamW", source)  # conclusion
    c.says(  # discussion
        rf"A Celo2 update costs {ratio:.0f} times an AdamW update, yet a run was only {longer:.1f}\% longer", source
    )
    c.says(rf"run {longer:.1f}\% longer. ELO-Celo2", source)  # conclusion
    c.says(rf"at {longer_elo:.1f}\% more time per run than AdamW", source)  # conclusion
    c.holds(
        max(stats[arm][0] for arm in FOUR) < 4 * 60 and min(stats[arm][0] for arm in FOUR) > 2 * 60,
        "a training run took a few hours",
        source,
    )
    c.says("to keep a training run to a few hours on a single consumer GPU", source)


# ----------------------------------------------------------------------------- size of the update steps


def check_update_size(c: Checks) -> None:
    c.section = "size of the update"
    source = rel(OUT / "training_dynamics.csv")
    cfg, sizes = config(), model_sizes()
    max_steps = cfg["train"]["max_steps"]
    rows = [r for r in read_csv(OUT / "training_dynamics.csv") if r["quantity"] == "update_norm"]
    overall = next(r for r in rows if int(r["first_step"]) == 1 and int(r["last_step"]) == max_steps)
    celo2, adamw = float(overall["celo2_mean"]), float(overall["adamw_mean"])
    c.says(
        f"the AdamW steps were {adamw / celo2:.1f} times larger than the Celo2 steps ({f(adamw)} against {f(celo2)})",
        source,
    )

    # Root mean square per entry of the direction: the norm of the update divided by the learning rate
    # (averaged over the schedule) and by the square root of the number of parameters.
    def direction_rms(arm: str, norm: float) -> float:
        return norm / (mean_learning_rate(arm) * math.sqrt(sizes["total"]))

    c.holds(
        round(direction_rms("adamw", adamw), 1) == 0.2,
        "the AdamW direction has a root mean square of about 0.2 per entry",
        source,
    )
    c.says("which corresponds to a root mean square of about 0.2 per entry", source)
    c.holds(
        abs(direction_rms("celo2", celo2) - 1) < 0.01,
        "the Celo2 direction has a root mean square of one per entry",
        source,
    )

    windows: dict[int, list[float]] = {}
    for r in read_csv(DATA / "train_windows.csv"):
        if r["arm"] == "celo2":
            windows.setdefault(int(r["first_step"]), []).append(float(r["update_norm"]))
    spread = max((max(values) - min(values)) / max(values) for values in windows.values())
    c.holds(
        all(len(values) == 5 for values in windows.values()) and spread < 0.002 / 100,
        "the norm of the Celo2 update differs between the five folds by less than 0.002% in every window",
        rel(DATA / "train_windows.csv"),
    )
    width = config()["train"]["eval_every"]
    c.says(
        rf"differed between the five folds by less than 0.002\% in every window of {n(width)} steps",
        rel(DATA / "train_windows.csv"),
    )


# ------------------------------------------------------------------------------- breakdown by person size


def check_person_size(c: Checks) -> None:
    c.section = "breakdown by person size"
    source = rel(OUT / "strata.csv")
    strata = {(r["group"], r["quantity"]): r for r in read_csv(OUT / "strata.csv")}
    images = {r["group"]: int(r["images"]) for r in read_csv(OUT / "strata.csv")}
    counts = {(r["group"], r["count"]): int(r["images"]) for r in read_csv(OUT / "image_counts.csv")}

    def value(group: str, quantity: str, column: str) -> float:
        return float(strata[(group, quantity)][column])

    def interval(group: str, quantity: str) -> str:
        return f"$[{s(value(group, quantity, 'lo'))}, {s(value(group, quantity, 'hi'))}]$"

    # The bins of this table are recomputed at the evaluation resolution; Table I has the manifest's.
    bins = manifest()["counts"]["test_bins"]
    c.holds(images["person-free"] == bins["none"], "same person-free test images as in Table I", source)
    moved = abs(images["small person"] - bins["small"])
    c.holds(
        moved == abs(images["large person"] - bins["large"]), "the two person bins differ by the same count", source
    )
    c.says(rf"differ by {WORDS[moved]} images from those of Table~\ref{{tab:data}}", source)

    small = "small person"
    c.says(
        f"On the {n(images[small])} images with a small person the Celo2 ensemble had the higher micro Dice, "
        f"{f(value(small, 'micro Dice', 'celo2'))} against {f(value(small, 'micro Dice', 'adamw'))} "
        rf"(${s(value(small, 'micro Dice', 'diff'))}$, 95\% interval {interval(small, 'micro Dice')}), and the "
        f"higher Dice on {counts[(small, 'celo2 has the higher Dice')]} images against "
        f"{counts[(small, 'adamw has the higher Dice')]}",
        source,
    )
    large = "large person"
    c.says(
        f"On the {n(images[large])} images with a large person the AdamW ensemble was ahead by "
        f"{f(-value(large, 'micro Dice', 'diff'))} ({interval(large, 'micro Dice')} for Celo2 minus AdamW)",
        source,
    )
    free = "person-free"
    c.says(
        f"On the {n(images[free])} images without a person the AdamW ensemble predicted an empty mask more often, "
        rf"on {value(free, 'share predicted empty', 'adamw') * 100:.1f}\% of the images against "
        rf"{value(free, 'share predicted empty', 'celo2') * 100:.1f}\%",
        source,
    )
    person = "with person"
    c.says(
        f"over the {n(images[person])} images with a person the mean per-image Dice of the Celo2 ensemble was the "
        rf"higher one (${s(value(person, 'mean per-image Dice', 'diff'))}$, "
        f"{interval(person, 'mean per-image Dice')})",
        source,
    )
    c.holds(
        value("all", "mean per-image Dice", "diff") < 0 < value(person, "mean per-image Dice", "diff"),
        "the macro difference favors AdamW over all images and Celo2 over the images with a person",
        source,
    )
    missed = "missed by both (tp = 0)"
    c.says(
        f"Both ensembles missed the person entirely on {counts[(person, missed)]} images, {counts[(small, missed)]} "
        "of them with a small person",
        rel(OUT / "image_counts.csv"),
    )
    c.holds(
        value(small, "micro Dice", "diff") > 0 and value(small, "mean per-image Dice", "diff") > 0,
        "the Celo2 ensemble segmented small people better (micro and per-image Dice)",
        source,
    )
    c.holds(
        counts[(free, "empty only in adamw")] > counts[(free, "empty only in celo2")],
        "the Celo2 ensemble raised more false alarms on images without people",
        rel(OUT / "image_counts.csv"),
    )

    # The table's "all" row must be the report's ensemble result.
    c.holds(
        all(math.isclose(value("all", "micro Dice", arm), ensemble_dice()[arm], abs_tol=5e-7) for arm in ARMS),
        "the 'all' row is the report's ensemble micro Dice",
        rel(REPORT / "per_fold.csv"),
    )


# ----------------------------------------------------------------------------------- the added arm


def check_added_arm(c: Checks) -> None:
    """ELO-Celo2, added after the primary result (decision D39): every number the text gives for it."""
    c.section = "the added arm, ELO-Celo2"
    source = rel(REPORT / "added_arms.csv")
    dice = test_dice_all()
    elo, adamw, celo2 = dice[ELO], dice["adamw"], dice["celo2"]
    mean, sd = mean_sd(elo)
    c.says(rf"{f(mean)} $\pm$ {f(sd)} for ELO-Celo2 and", source)  # abstract
    c.says(rf"ELO-Celo2 reached a test micro Dice of ${f(mean)} \pm {f(sd)}$", source)
    c.holds(
        mean == max(d.mean() for d in dice.values()) and sd == min(mean_sd(d)[1] for d in dice.values()),
        "ELO-Celo2 has the highest mean and the smallest spread of the four",
        source,
    )

    report = {
        (r["comparison"], r["fold"]): float(r["difference"])
        for r in read_csv(REPORT / "added_arms.csv")
        if r["difference"]
    }
    stats = {}
    for other, values in (("adamw", adamw), ("celo2", celo2)):
        d = paired_fold_difference(elo, values)
        stats[other] = d
        for row, key in SUMMARY_ROWS.items():
            c.holds(
                math.isclose(report[f"{ELO} - {other}", row], d[key], rel_tol=1e-9),
                f"the report's {row} of ELO-Celo2 minus {other} is the statistic of the five fold differences",
                source,
            )
        c.holds(bool(np.all(elo > values)), f"ELO-Celo2 was ahead of {other} on all five folds", source)
    a, b = stats["adamw"], stats["celo2"]
    lead_a, lead_b = elo - adamw, elo - celo2
    c.says(
        rf"ELO-Celo2 was {f(a['mean'])} above it ([{signed_text(a['lo'])}, {signed_text(a['hi'])}])",
        source,
    )  # abstract
    c.says(
        f"by {f(lead_a.min())} to {f(lead_a.max())}, with a mean paired difference of ${s(a['mean'])}$, "
        rf"$s_d = {f(a['sd'])}$ and a 95\% interval of $[{s(a['lo'])}, {s(a['hi'])}]$",
        source,
    )
    c.says(
        f"by {f(lead_b.min())} to {f(lead_b.max())}, with a mean of ${s(b['mean'])}$, $s_d = {f(b['sd'])}$ and an "
        f"interval of $[{s(b['lo'])}, {s(b['hi'])}]$",
        source,
    )
    c.says(f"Its lowest fold, {f(elo.min())}, lies above the highest fold of AdamW, {f(adamw.max())}", source)
    c.holds(elo.min() > adamw.max(), "the lowest fold of ELO-Celo2 is above the highest fold of AdamW", source)
    error = {arm: 1 - dice[arm].mean() for arm in ALL}
    better = (error["adamw"] - error[ELO]) / error["adamw"] * 100
    c.says(rf"ELO-Celo2 was {better:.1f}\% better than AdamW ({f(error[ELO])} against {f(error['adamw'])})", source)
    c.says(  # introduction
        f"ELO-Celo2 was {f(a['mean'])} above AdamW and {f(b['mean'])} above Celo2, ahead on all five folds of both",
        source,
    )
    c.says(
        f"ahead of AdamW by {f(a['mean'])} ($[{s(a['lo'])}, {s(a['hi'])}]$) and of Celo2 by {f(b['mean'])} "
        f"($[{s(b['lo'])}, {s(b['hi'])}]$)",
        source,
    )  # conclusion
    c.says(
        f"ELO-Celo2 was {f(a['mean'])} Dice ({a['mean'] * 100:.1f} percentage points) ahead of AdamW", source
    )  # discussion
    deficit = paired_fold_difference(celo2, adamw)["mean"]
    c.holds(1.8 < a["mean"] / -deficit < 2.2, "its lead is about twice the size of the deficit of Celo2", source)
    gain = {arm: ensemble_dice()[arm] - dice[arm].mean() for arm in ALL}
    c.holds(0.70 < a["mean"] / gain["adamw"] < 0.80, "about three quarters of what ensembling adds", source)
    c.says(rf"and ELO-Celo2 to {(mean / adamw.mean() - 1) * 100:.1f}\% above it", source)  # discussion, transfer

    # the other metrics, the validation folds, the ensembles
    source = rel(REPORT / "metrics_summary.csv")
    summary = {(r["arm"], r["metric"]): float(r["mean"]) for r in read_csv(REPORT / "metrics_summary.csv")}
    metrics = sorted({metric for _, metric in summary})
    c.holds(
        len(metrics) == 8 and all(summary[ELO, m] > max(summary[arm, m] for arm in ARMS) for m in metrics),
        "ELO-Celo2 had the highest mean in all eight metrics",
        source,
    )
    c.says("ELO-Celo2 had the highest mean in all eight metrics", source)

    source = rel(REPORT / "cv_validation.csv")
    val = {arm: np.array([float(r["best_val_dice"]) for r in fold_runs()[arm]]) for arm in ALL}
    v_mean, v_sd = mean_sd(val[ELO])
    va, vb = paired_fold_difference(val[ELO], val["adamw"]), paired_fold_difference(val[ELO], val["celo2"])
    c.says(rf"micro Dice averaged ${f(v_mean)} \pm {f(v_sd)}$, and it was ahead of AdamW and of Celo2", source)
    c.holds(bool(np.all(val[ELO] > val["adamw"]) and np.all(val[ELO] > val["celo2"])), "ahead on every fold", source)
    c.says(
        rf"difference was ${s(va['mean'])}$ against AdamW (95\% interval $[{s(va['lo'])}, {s(va['hi'])}]$) and "
        rf"${s(vb['mean'])}$ against Celo2 ($[{s(vb['lo'])}, {s(vb['hi'])}]$)",
        source,
    )

    source = rel(REPORT / "bootstrap.csv")
    boot = {r["comparison"].split(",")[0]: r for r in read_csv(REPORT / "bootstrap.csv")}
    ens = ensemble_dice()
    ba, bc = boot[f"{ELO}_ensemble - adamw_ensemble"], boot[f"{ELO}_ensemble - celo2_ensemble"]
    for row, other in ((ba, "adamw"), (bc, "celo2")):
        c.holds(
            math.isclose(float(row["diff"]), ens[ELO] - ens[other]), f"the bootstrap is of ELO-Celo2 - {other}", source
        )
    c.says(
        f"reached a micro Dice of {f(ens[ELO])}, which is ${s(float(ba['diff']))}$ above the AdamW ensemble "
        rf"(bootstrap 95\% interval $[{s(float(ba['lo']))}, {s(float(ba['hi']))}]$) and ${s(float(bc['diff']))}$ "
        rf"above the Celo2 ensemble ($[{s(float(bc['lo']))}, {s(float(bc['hi']))}]$)",
        source,
    )
    c.says(f"Ensembling raised its micro Dice by {f(gain[ELO])}", source)

    # the screen
    source = rel(DATA / "training_runs.csv")
    scores = screen()
    lrs = sorted(scores[ELO])
    c.holds(
        all(scores[ELO][lr] > scores["celo2"][lr] for lr in lrs[:4])
        and all(scores[ELO][lr] < scores["celo2"][lr] for lr in lrs[4:])
        and len(lrs) == 6,
        "ELO-Celo2 scored higher than Celo2 at the four lowest learning rates and lower at the two highest",
        source,
    )
    elo_settings = config()["optim.elo_celo2"]
    fast = elo_settings["mult_1d"] * max(lrs)
    c.says(
        rf"at ${lr_tex(max(lrs))}$, where its one-axis parameters are updated at ${lr_tex(fast)}$, it scored "
        f"{f(scores[ELO][max(lrs)])}",
        source,
    )
    best = best_lr()
    cost = {
        arm: (scores[arm][best[arm]] - scores[arm][lrs_below], scores[arm][best[arm]] - scores[arm][lrs_above])
        for arm in ALL
        for lrs_below, lrs_above in [
            (max(lr for lr in scores[arm] if lr < best[arm]), min(lr for lr in scores[arm] if lr > best[arm]))
        ]
    }
    c.says(f"and {f(cost[ELO][0], 3)} and {f(cost[ELO][1], 3)} for ELO-Celo2", source)
    c.holds(
        all(cost["celo2"][i] > max(cost["adamw"][i], cost[ELO][i]) for i in (0, 1)),
        "Celo2 was the most sensitive of the three around its optimum",
        source,
    )

    # the settings and the weights
    source = rel(CONFIG)
    c.says(f"clipped to a global Euclidean norm of at most {elo_settings['clip_norm']:.1f}", source)
    c.says(
        rf"at {elo_settings['mult_1d']:.0f} times the learning rate, ${elo_settings['mult_1d']:.0f}\,\eta_t$", source
    )
    c.holds(elo_settings["bias_correction"] is True, "the accumulators are bias-corrected in the ELO-Celo2 arm", source)
    c.holds(elo_settings["weight_decay"] == config()["optim.celo2"]["weight_decay"], "the same weight decay", source)
    theta = celo2_optax.Celo2Transformation().init_meta_params(jax.random.PRNGKey(0))["ff_mod_stack"]["~"]
    c.says(
        f"mapped the {len(theta)} tensors ({sum(w.size for w in theta.values())} weights)",
        "celo2_optax.Celo2Transformation.init_meta_params",
    )
    c.holds(
        "scale_by_celo2(theta, orthogonalize=True, bias_correction=bias_correction)"
        in inspect.getsource(segstudy.optim.elo_celo2),
        "the ELO-Celo2 arm uses the reference implementation of the Celo2 update",
        "src/segstudy/optim/elo_celo2.py",
    )

    # what the ELO paper reports (read on 2026-11-14, recorded in the research note)
    paper = {"adamw": (75.81, 74.03), "celo2": (75.76, 75.86), ELO: (76.11, 76.42)}
    for row in ("| AdamW | 75.81 ± 0.07 | 74.03 ± 0.11 |", "| Celo2 | 75.76 ± 0.11 | 75.86 ± 0.05 |"):
        c.recorded(CELO_FAMILY, row)
    c.recorded(CELO_FAMILY, "| ELO-Celo2 | **76.11 ± 0.09** | **76.42 ± 0.28** |")
    c.says(
        rf"accuracies of {paper['adamw'][0]}\%, {paper['celo2'][0]}\% and {paper[ELO][0]}\% for AdamW, Celo2 and "
        rf"ELO-Celo2 with the ResNet-50, and of {paper['adamw'][1]}\%, {paper['celo2'][1]}\% and {paper[ELO][1]}\% "
        "with the ViT-B/16",
        rel(CELO_FAMILY),
    )
    c.says(
        f"ahead of AdamW by {paper[ELO][0] - paper['adamw'][0]:.1f} percentage points of accuracy with a ResNet-50",
        rel(CELO_FAMILY),
    )

    # convergence
    source = rel(OUT / "convergence.csv")
    rows = read_csv(OUT / "convergence.csv")
    steps = [int(r["step"]) for r in rows]
    means = {arm: [float(r[f"{arm}_mean"]) for r in rows] for arm in ALL}
    c.holds(
        all(e > max(x, y) for e, x, y in zip(means[ELO], means["celo2"], means["adamw"], strict=True))
        and len(rows) == 10,
        "ELO-Celo2 had the highest mean validation micro Dice at all ten validations",
        source,
    )
    over_adamw = {int(r["step"]): float(r[f"{ELO}_minus_adamw_mean"]) for r in rows}
    over_celo2 = {int(r["step"]): float(r[f"{ELO}_minus_celo2_mean"]) for r in rows}
    c.holds(
        all(int(r[f"folds_{ELO}_ahead_of_adamw"]) == 5 for r in rows), "ahead of AdamW on all folds, always", source
    )
    first, second = sorted(sorted(steps, key=lambda step: -over_adamw[step])[:2])
    c.says(
        f"by {f(over_adamw[first], 3)} at steps {n(first)} and {n(second)} and by {f(over_adamw[steps[-1]], 3)} at "
        "the last validation",
        source,
    )
    c.holds(f(over_adamw[first], 3) == f(over_adamw[second], 3), "the two largest gaps round to the same value", source)
    later = [over_celo2[step] for step in steps[1:]]
    c.says(
        f"ahead of Celo2 by {f(over_celo2[steps[0]], 3)} at the first validation and by {f(min(later), 3)} to "
        f"{f(max(later), 3)} at the others",
        source,
    )
    not_all = [
        (int(r["step"]), int(r[f"folds_{ELO}_ahead_of_celo2"]))
        for r in rows
        if int(r[f"folds_{ELO}_ahead_of_celo2"]) < 5
    ]
    c.holds(len(not_all) == 1 and not_all[0][1] == 4, "ahead of Celo2 on all folds except one fold at one step", source)
    c.says(f"on all five folds except for one fold at step {n(not_all[0][0])}", source)

    targets = {
        (r["target"], r["arm"]): [int(r[f"fold{k}"]) for k in range(5)] for r in read_csv(OUT / "steps_to_target.csv")
    }

    def steps_text(values: list[int]) -> str:
        distinct = sorted(set(values))
        return ", ".join(n(v) for v in distinct[:-1]) + f" or {n(distinct[-1])}"

    c.says(
        f"micro Dice of 0.85 at step {steps_text(targets['0.85', ELO])} and one of 0.86 at step "
        f"{steps_text(targets['0.86', ELO])}, in every fold earlier than AdamW",
        rel(OUT / "steps_to_target.csv"),
    )
    c.holds(
        all(e < x for t in ("0.85", "0.86") for e, x in zip(targets[t, ELO], targets[t, "adamw"], strict=True)),
        "ELO-Celo2 reached both targets earlier than AdamW in every fold",
        rel(OUT / "steps_to_target.csv"),
    )

    # training loss, update and gradient size
    source = rel(OUT / "training_dynamics.csv")
    dynamics = read_csv(OUT / "training_dynamics.csv")
    loss = [
        r for r in dynamics if r["quantity"] == "loss" and not (r["first_step"] == "1" and r["last_step"] == "12500")
    ]
    c.holds(
        len(loss) == 10 and all(int(r[f"folds_{ELO}_lower_than_celo2"]) == 5 for r in loss),
        "the loss of ELO-Celo2 was below that of Celo2 in every window on every fold",
        source,
    )
    c.holds(
        int(loss[0][f"folds_{ELO}_lower_than_adamw"]) == 0, "above AdamW over the first window on every fold", source
    )
    c.says(f"({f(float(loss[0][f'{ELO}_mean']), 3)} against {f(float(loss[0]['adamw_mean']), 3)})", source)
    window = n(config()["train"]["eval_every"])
    c.says(f"below that of Celo2 in every window of {window} steps on every fold", source)
    c.says(f"above that of AdamW over the first {window} steps on every fold", source)
    below_from = [r for r in loss if int(r["first_step"]) >= 2501]
    c.holds(
        all(int(r[f"folds_{ELO}_lower_than_adamw"]) == 5 for r in below_from), "below AdamW from step 2,501 on", source
    )
    c.holds(
        int(loss[1][f"folds_{ELO}_lower_than_adamw"]) < 5, "not yet below AdamW on every fold before step 2,501", source
    )
    c.says("from step 2,501 on; over the last 1,250 steps it averaged " + f(float(loss[-1][f"{ELO}_mean"])), source)
    best_steps = Counter(int(r["best_step"]) for r in fold_runs()[ELO])
    c.holds(
        best_steps == Counter({11250: 4, 12500: 1}),
        "the best checkpoint of ELO-Celo2 was the last one on one fold and the one before it on four",
        rel(DATA / "training_runs.csv"),
    )
    c.says("Its best checkpoint was the last one on one fold and the one before it on four", source)

    whole = {r["quantity"]: r for r in dynamics if r["first_step"] == "1" and r["last_step"] == "12500"}
    c.says(f"Celo2 ({f(float(whole['update_norm'][f'{ELO}_mean']))} for both), although", source)
    c.holds(
        f(float(whole["update_norm"][f"{QUANT}_mean"])) == f(float(whole["update_norm"][f"{ELO}_mean"])),
        "the update norms of ELO-Celo2 and Quant-ELO-Celo2 round to the same value",
        source,
    )
    c.holds(
        abs(float(whole["update_norm"][f"{ELO}_mean"]) / float(whole["update_norm"]["celo2_mean"]) - 1) < 0.02,
        "the update of ELO-Celo2 had almost the same norm as that of Celo2",
        source,
    )
    sizes = model_sizes()
    c.says(
        rf"their one-axis parameters move {elo_settings['mult_1d']:.0f} times faster: they are "
        rf"{sizes['vector_parameters'] / sizes['total'] * 100:.2f}\% of the parameters",
        "the model",
    )
    grad = [float(r[f"{ELO}_mean"]) for r in dynamics if r["quantity"] == "grad_norm"][:10]
    c.says(f"was between {f(min(grad), 1)} and {f(max(grad), 1)} during the ELO-Celo2 runs", source)
    c.holds(min(grad) > elo_settings["clip_norm"], "the clipping was active on average in every window", source)
    c.says(f"averaged over each window of {window} steps and over the folds", source)
    c.says(
        f"so the clipping at {elo_settings['clip_norm']:.1f} rescaled the gradient in every one of these windows",
        source,
    )

    # breakdown by person size
    source = rel(OUT / "strata.csv")
    strata = {(r["group"], r["quantity"]): r for r in read_csv(OUT / "strata.csv")}
    counts = {(r["group"], r["count"]): int(r["images"]) for r in read_csv(OUT / "image_counts.csv")}
    with_people = ("with person", "small person", "large person")
    c.holds(
        all(
            float(strata[g, q][f"{ELO}_minus_{other}"]) > 0
            for g in with_people
            for q in ("micro Dice", "mean per-image Dice")
            for other in ARMS
        ),
        "the ELO-Celo2 ensemble was ahead of the other two in every bin that contains people",
        source,
    )

    def pair(group: str, quantity: str, other: str) -> str:
        r = strata[group, quantity]
        name = f"{ELO}_minus_{other}"
        return f"${s(float(r[name]))}$", f"$[{s(float(r[name + '_lo']))}, {s(float(r[name + '_hi']))}]$"

    small, large = pair("small person", "micro Dice", "adamw"), pair("large person", "micro Dice", "adamw")
    c.says(f"{small[0]} in micro Dice ({small[1]}) against {large[0]} ({large[1]})", source)
    c.says(
        f"higher Dice on {counts['small person', f'{ELO} higher than adamw']} of the small-person images against "
        f"{counts['small person', f'adamw higher than {ELO}']}",
        rel(OUT / "image_counts.csv"),
    )
    empty = strata["person-free", "share predicted empty"]
    diff = pair("person-free", "share predicted empty", "adamw")
    c.says(rf"an empty mask on {float(empty[ELO]) * 100:.1f}\% of the images", source)
    c.says(f"(difference {diff[0]}, {diff[1]}) and more often than Celo2", source)
    c.holds(
        float(empty[ELO]) > float(empty["celo2"]), "ELO-Celo2 predicted an empty mask more often than Celo2", source
    )
    c.says(
        f"All four ensembles missed the person entirely on {counts['with person', 'missed by all four (tp = 0)']} "
        f"images, {counts['small person', 'missed by all four (tp = 0)']} of them with a small person",
        rel(OUT / "image_counts.csv"),
    )


# --------------------------------------------------------------------- the fourth arm, Quant-ELO-Celo2


def check_fourth_arm(c: Checks) -> None:
    """Quant-ELO-Celo2, added after ELO-Celo2 (decisions D43 to D46): every number the text gives for it."""
    c.section = "the fourth arm, Quant-ELO-Celo2"
    import quantlo.layer as layer  # the circuit the arm ran; imported here: only this section needs it
    from quantlo.checkpoint import expected_shapes

    # --- the network and its meta-training (Methods)
    source = "src/quantlo/layer.py"
    shapes = expected_shapes()
    total = sum(int(np.prod(shape)) for shape in shapes.values())
    quantum = sum(int(np.prod(shapes[name])) for name in ("q_scale", "q_offset", "q_theta"))
    c.holds(
        (layer.N_QUBITS, layer.N_ROUNDS, layer.N_FEATURES, layer.N_OUTPUTS, layer.N_PARAMS) == (4, 3, 8, 8, 72)
        and quantum == layer.N_PARAMS,
        "the layer has four qubits, three rounds, 8 inputs, 8 outputs and 72 trainable values",
        source,
    )
    c.says(
        f"is replaced by a circuit on four qubits with {layer.N_PARAMS} trainable values, so the network keeps its "
        f"{total} values",
        source,
    )
    c.says(f"which maps 8 values to 8 values with {8 * 8 + 8} weights and a ReLU", source)
    c.says("It has three rounds, each with its own trainable values", source)
    per_round = layer.N_PARAMS // layer.N_ROUNDS // 3
    c.says(
        f"A round has {per_round} scales, {per_round} offsets and {per_round} angles, which gives the "
        f"{layer.N_PARAMS} trainable values",
        source,
    )
    c.says(f"a vector of {2**layer.N_QUBITS} real amplitudes", source)
    c.holds(
        [gate.qubits for gate in layer.gate_sequence() if gate.kind == "cnot"][:4] == [(0, 1), (1, 2), (2, 3), (3, 0)],
        "the four CNOT gates of a block form a ring",
        source,
    )
    c.says("in which one hidden layer of the update network is replaced by a simulated four-qubit circuit", source)
    features = sum(shape[0] for name, shape in shapes.items() if name.startswith("w0"))
    hidden, outputs = shapes["b0"][0], shapes["b2"][0]
    c.says(
        f"The first layer ({features} features to {hidden} values, ReLU) and the output layer ({hidden} values to "
        f"{outputs}) are unchanged",
        "src/quantlo/checkpoint.py",
    )
    command = (REPO / "metatrain" / "run_quant.sh").read_text()
    sizes = set(re.findall(r"-(\d+)x(\d+)x\d", command))  # the image size in the names of the four tasks
    c.holds(
        len(sizes) == 1 and "expert_optim=muon" in command and command.count("-8x8x") == 4,
        "the meta-training command names four tasks of one image size and Muon as the expert",
        "metatrain/run_quant.sh",
    )
    (height, width), *_ = sizes
    c.says(
        rf"on the same four classification tasks of ${height} \times {width}$ images, with Muon as the expert",
        "metatrain/run_quant.sh",
    )
    c.says(  # ELO-Celo2's training loss, a sentence of the convergence section
        f"was below that of Celo2 in every window of {n(config()['train']['eval_every'])} steps on every fold. It was",
        rel(CONFIG),
    )

    record_path = REPO / "metatrain" / "runs" / "quant_elo_celo2" / "record.json"
    record = json.loads(record_path.read_text())
    source = rel(record_path)
    hours = record["run_seconds"] / 3600
    c.says(f"{n(record['outer_steps'])} outer steps on the same four classification tasks", source)
    c.says(f"on the GPU of this study, in {hours:.1f}~hours", source)
    c.says(f"the meta-training of Quant-ELO-Celo2 took {hours:.1f}~hours more", source)
    c.holds(
        record["weights"]["used_by_the_study"] == "averaged"
        and record["weights"]["averaged"]["sha256"] == config()["optim.quant_elo_celo2"]["theta_sha256"],
        "the arm ran with the averaged weight file of the recorded meta-training run",
        source,
    )
    c.recorded(record_path, "97500, 98000, 98500, 99000, 99500, 100000")  # the six averaged checkpoints
    c.says("the mean of the checkpoints of the last 2,500 outer steps, which are six", source)
    evaluation = record["evaluation"]
    c.recorded(record_path, "2000 steps, batch 64, seeds 0, 1, 2")
    c.says(
        "each trained for 2,000 steps with three seeds: the mean test accuracy was "
        f"{evaluation['averaged']['test_accuracy']:.3f} with the quantum-layer network and "
        f"{evaluation['elo_celo2_published']['test_accuracy']:.3f} with the published weights",
        source,
    )
    c.says(  # the floor was run after the segmentation runs (record: "run 2026-11-19 as a floor")
        f"gave {evaluation['untrained_step2']['test_accuracy']:.3f} for the same network before meta-training, "
        "where chance is 0.10",
        source,
    )
    c.recorded(record_path, "run 2026-11-19 as a floor")
    moved = record["weights"]["largest_change_of_a_value_between_steps_2_and_100000"]["q_theta"]
    c.says(f"the largest change of an angle over meta-training was {moved:.2f}~rad", source)

    # --- the planned comparison and the one beside it (abstract, introduction, results, discussion, conclusion)
    source = rel(REPORT / "added_arms.csv")
    dice = test_dice_all()
    quant, elo, adamw = dice[QUANT], dice[ELO], dice["adamw"]
    mean, sd = mean_sd(quant)
    report = {
        (r["comparison"], r["fold"]): float(r["difference"])
        for r in read_csv(REPORT / "added_arms.csv")
        if r["difference"]
    }
    stats = {}
    for other, values in ((ELO, elo), ("adamw", adamw)):
        d = paired_fold_difference(quant, values)
        stats[other] = d
        for row, key in SUMMARY_ROWS.items():
            c.holds(
                math.isclose(report[f"{QUANT} - {other}", row], d[key], rel_tol=1e-9),
                f"the report's {row} of Quant-ELO-Celo2 minus {other} is the statistic of the five fold differences",
                source,
            )
    qe, qa = stats[ELO], stats["adamw"]
    behind = elo - quant
    c.says(rf"{f(mean)} $\pm$ {f(sd)} for Quant-ELO-Celo2 (mean $\pm$ standard deviation of five models)", source)
    c.says(
        rf"Quant-ELO-Celo2 was {f(-qe['mean'])} below ELO-Celo2 ([{signed_text(qe['lo'])}, {signed_text(qe['hi'])}]), "
        "the comparison planned for it, and its interval against AdamW included zero "
        rf"([{signed_text(qa['lo'])}, {signed_text(qa['hi'])}])",
        source,
    )  # abstract
    c.says(f"Quant-ELO-Celo2 was {f(-qe['mean'])} below ELO-Celo2, behind on all five folds", source)  # introduction
    c.says(rf"Quant-ELO-Celo2 reached a test micro Dice of ${f(mean)} \pm {f(sd)}$", source)
    c.holds(bool(np.all(behind > 0)), "Quant-ELO-Celo2 was behind ELO-Celo2 on all five folds", source)
    c.says(
        f"it was behind ELO-Celo2 on all five folds, by {f(behind.min())} to {f(behind.max())}, with a mean paired "
        rf"difference of ${s(qe['mean'])}$, $s_d = {f(qe['sd'])}$ and a 95\% interval of "
        rf"$[{s(qe['lo'])}, {s(qe['hi'])}]$",
        source,
    )
    c.holds(qe["hi"] < 0, "the interval of the planned comparison lies below zero: no gain", source)
    c.says("The interval lies below zero", source)
    error = {arm: 1 - dice[arm].mean() for arm in FOUR}
    worse = (error[QUANT] - error[ELO]) / error[ELO] * 100
    c.says(
        rf"Quant-ELO-Celo2 was {worse:.1f}\% worse than ELO-Celo2 ({f(error[QUANT])} against {f(error[ELO])})", source
    )
    c.says(
        rf"Against AdamW its mean paired difference was ${s(qa['mean'])}$ with $s_d = {f(qa['sd'])}$ and a 95\% "
        rf"interval of $[{s(qa['lo'])}, {s(qa['hi'])}]$, which includes zero",
        source,
    )
    ahead = quant - adamw
    c.holds(qa["lo"] < 0 < qa["hi"], "the interval of the difference from AdamW includes zero", source)
    c.holds(
        bool(np.all(ahead > 0)) and int(np.sum(ahead < 0.0005)) == 3,
        "ahead of AdamW on all five folds, by less than 0.0005 on three of them",
        source,
    )
    c.says("It was ahead of AdamW on all five folds, but by less than 0.0005 on three of them", source)
    c.says(  # discussion
        f"Quant-ELO-Celo2 was {f(-qe['mean'])} Dice below ELO-Celo2 on the test set, on every fold", source
    )
    c.says(  # conclusion
        rf"behind ELO-Celo2 by {f(-qe['mean'])} ($[{s(qe['lo'])}, {s(qe['hi'])}]$)", source
    )
    c.says("The paper thus reports five comparisons where one was planned at the start", source)
    c.says("five comparisons are now reported, on one test set, without adjustment", source)
    c.holds(  # the report also holds the fifth arm's three comparisons (D54), after these four
        list(dict.fromkeys(comparison for comparison, _ in report))[:4]
        == ["elo_celo2 - adamw", "elo_celo2 - celo2", "quant_elo_celo2 - elo_celo2", "quant_elo_celo2 - adamw"],
        "the report holds four added comparisons beside the primary one",
        source,
    )

    source = rel(REPORT / "metrics_summary.csv")
    summary = {(r["arm"], r["metric"]): float(r["mean"]) for r in read_csv(REPORT / "metrics_summary.csv")}
    metrics = sorted({metric for _, metric in summary})
    c.holds(
        len(metrics) == 8 and all(sorted(FOUR, key=lambda arm, m=m: -summary[arm, m])[1] == QUANT for m in metrics),
        "Quant-ELO-Celo2 had the second highest mean in all eight metrics",
        source,
    )
    c.says("Its mean was the second highest of the four optimizers in all eight metrics", source)

    # --- validation folds and ensembles
    source = rel(REPORT / "cv_validation.csv")
    val = {arm: np.array([float(r["best_val_dice"]) for r in fold_runs()[arm]]) for arm in FOUR}
    v_mean, v_sd = mean_sd(val[QUANT])
    ve, va = paired_fold_difference(val[QUANT], val[ELO]), paired_fold_difference(val[QUANT], val["adamw"])
    c.says(
        rf"its best micro Dice averaged ${f(v_mean)} \pm {f(v_sd)}$, with a paired difference of ${s(ve['mean'])}$ "
        rf"against ELO-Celo2 (95\% interval $[{s(ve['lo'])}, {s(ve['hi'])}]$) and of ${s(va['mean'])}$ against AdamW "
        rf"($[{s(va['lo'])}, {s(va['hi'])}]$)",
        source,
    )
    source = rel(REPORT / "bootstrap.csv")
    boot = {r["comparison"].split(",")[0]: r for r in read_csv(REPORT / "bootstrap.csv")}
    be, ba = boot[f"{QUANT}_ensemble - {ELO}_ensemble"], boot[f"{QUANT}_ensemble - adamw_ensemble"]
    ensembles = ensemble_dice()
    c.says(
        f"Its fold ensemble reached a micro Dice of {f(ensembles[QUANT])}, which is {f(-float(be['diff']))} below the "
        rf"ELO-Celo2 ensemble (bootstrap 95\% interval of the difference $[{s(float(be['lo']))}, "
        rf"{s(float(be['hi']))}]$) and "
        rf"{f(float(ba['diff']))} above the AdamW ensemble ($[{s(float(ba['lo']))}, {s(float(ba['hi']))}]$)",
        source,
    )
    c.holds(
        float(ba["lo"]) > 0 and qa["lo"] < 0,
        "against AdamW the bootstrap over test images excludes zero and the interval over folds does not",
        source,
    )
    c.says(f"Ensembling raised its micro Dice by {f(ensembles[QUANT] - mean)}", source)

    # --- learning-rate screen
    source = rel(DATA / "training_runs.csv")
    scores, best = screen(), best_lr()
    gap = {lr: scores[ELO][lr] - scores[QUANT][lr] for lr in scores[QUANT]}
    c.holds(all(value > 0 for value in gap.values()) and len(gap) == 6, "lower than ELO-Celo2 at all six rates", source)
    lrs = sorted(gap)
    step = {}
    for lr in scores[QUANT]:
        ratio = lr / best[QUANT]
        if 0.25 < ratio < 0.35 or 2.5 < ratio < 3.5:
            step[ratio < 1] = scores[QUANT][best[QUANT]] - scores[QUANT][lr]
    c.says(
        f"it scored lower at each of the six learning rates, by {f(gap[lrs[0]])} at the lowest and by "
        f"{f(gap[lrs[-1]])} at the highest, and lost {f(step[True], 3)} and {f(step[False], 3)} at a learning rate "
        "three times smaller or larger than its best",
        source,
    )

    # --- convergence (exploratory)
    source = rel(OUT / "convergence.csv")
    rows = read_csv(OUT / "convergence.csv")
    by_step = {int(r["step"]): r for r in rows}
    qe_mean = {step_: float(r[f"{QUANT}_minus_{ELO}_mean"]) for step_, r in by_step.items()}
    qe_folds = {step_: int(r[f"folds_{QUANT}_ahead_of_{ELO}"]) for step_, r in by_step.items()}
    qa_mean = {step_: float(r[f"{QUANT}_minus_adamw_mean"]) for step_, r in by_step.items()}
    qa_folds = {step_: int(r[f"folds_{QUANT}_ahead_of_adamw"]) for step_, r in by_step.items()}
    c.says(
        f"The two means differed by {f(abs(qe_mean[1250]), 3)} at the first validation and by less than 0.001 at the "
        "next two",
        source,
    )
    c.holds(
        abs(qe_mean[2500]) < 0.001 and abs(qe_mean[3750]) < 0.001, "less than 0.001 at steps 2,500 and 3,750", source
    )
    c.holds(qe_folds[3750] == 4, "ahead of ELO-Celo2 on four folds at step 3,750", source)
    c.says("at step 3,750 Quant-ELO-Celo2 was ahead on four folds", source)
    late = [qe_mean[step_] for step_ in by_step if step_ >= 8750]
    c.holds(all(qe_folds[step_] == 0 for step_ in by_step if step_ >= 8750), "behind on all folds from 8,750", source)
    c.says(f"From step 8,750 on it was behind on all five folds, by {f(-max(late), 3)} to {f(-min(late), 3)}", source)
    targets = {
        (r["target"], r["arm"]): [r[f"fold{k}"] for k in range(5)] for r in read_csv(OUT / "steps_to_target.csv")
    }
    c.holds(
        targets["0.85", QUANT] == targets["0.85", ELO],
        "0.85 was first reached at the same validation as ELO-Celo2 in every fold",
        rel(OUT / "steps_to_target.csv"),
    )
    c.says("of 0.85 at the same validation as ELO-Celo2 in every fold", rel(OUT / "steps_to_target.csv"))
    c.holds(
        all(qa_folds[step_] == 5 for step_ in by_step if step_ <= 10_000) and qa_folds[12_500] == 4,
        "ahead of AdamW on all five folds until step 10,000 and on four at the last validation",
        source,
    )
    c.says(
        f"it was ahead on all five folds until step 10,000, by {f(qa_mean[2500], 3)} at steps 2,500 and "
        f"3,750, and by {f(qa_mean[12500], 3)} at the last validation, where it was ahead on four folds",
        source,
    )
    c.holds(
        f(qa_mean[3750], 3) == f(qa_mean[2500], 3), "the same lead at steps 2,500 and 3,750, to three places", source
    )

    source = rel(OUT / "training_dynamics.csv")
    dynamics = read_csv(OUT / "training_dynamics.csv")
    loss = [r for r in dynamics if r["quantity"] == "loss" and int(r["last_step"]) - int(r["first_step"]) == 1249]
    c.holds(
        len(loss) == 10
        and all(int(r[f"folds_{QUANT}_lower_than_{ELO}"]) == 0 for r in loss)
        and all(int(r[f"folds_{QUANT}_lower_than_celo2"]) == 5 for r in loss),
        "the training loss lay above ELO-Celo2's and below Celo2's in every window on every fold",
        source,
    )
    c.says(
        "above that of ELO-Celo2 and below that of Celo2 in every window of 1,250 steps on every fold. Over the last "
        f"1,250 steps it averaged {f(float(loss[-1][f'{QUANT}_mean']))}",
        source,
    )
    best_steps = Counter(int(r["best_step"]) for r in fold_runs()[QUANT])
    c.holds(
        best_steps == Counter({12500: 4, 11250: 1}),
        "the best checkpoint of Quant-ELO-Celo2 was the last one on four folds and the one before it on one",
        rel(DATA / "training_runs.csv"),
    )
    c.says("Its best checkpoint was the last one on four folds and the one before it on one", source)

    # --- by person size (exploratory)
    source = rel(OUT / "strata.csv")
    strata = {(r["group"], r["quantity"]): r for r in read_csv(OUT / "strata.csv")}
    counts = {(r["group"], r["count"]): int(r["images"]) for r in read_csv(OUT / "image_counts.csv")}
    name = f"{QUANT}_minus_{ELO}"

    def pair(group: str, quantity: str) -> tuple[str, str]:
        r = strata[group, quantity]
        return f"${s(float(r[name]))}$", f"$[{s(float(r[f'{name}_lo']))}, {s(float(r[f'{name}_hi']))}]$"

    c.holds(
        all(
            float(strata[group, quantity][name]) < 0
            for group in ("with person", "small person", "large person")
            for quantity in ("micro Dice", "mean per-image Dice")
        ),
        "behind the ELO-Celo2 ensemble in every bin with people, in micro Dice and in mean per-image Dice",
        source,
    )
    small, large = pair("small person", "micro Dice"), pair("large person", "micro Dice")
    c.says(
        f"by {f(-float(strata['small person', 'micro Dice'][name]))} in micro Dice on small people (interval of the "
        f"difference {small[1]}) and by {f(-float(strata['large person', 'micro Dice'][name]))} on large ones "
        f"({large[1]})",
        source,
    )
    c.says(
        f"it had the higher Dice on {n(counts['with person', f'{QUANT} higher than {ELO}'])} of the images with a "
        f"person against {n(counts['with person', f'{ELO} higher than {QUANT}'])}",
        rel(OUT / "image_counts.csv"),
    )
    empty = strata["person-free", "share predicted empty"]
    diff = pair("person-free", "share predicted empty")
    c.says(
        rf"an empty mask on {float(empty[QUANT]) * 100:.1f}\% of the images (difference from ELO-Celo2 {diff[0]}, "
        f"{diff[1]})",
        source,
    )
    grad = [float(r[f"{QUANT}_mean"]) for r in dynamics if r["quantity"] == "grad_norm"][:10]
    c.holds(
        min(grad) > 1.0, "the clipping at 1.0 was active on average in every window of the Quant-ELO-Celo2 runs", source
    )


# ------------------------------------------- statements added after the review of the article (D48)


def check_review_corrections(c: Checks) -> None:
    """The numbers of the sentences added on 2026-11-21, after the article was reviewed (decision D48).

    The review found no wrong number. It found statements that said more than the records support, and settings
    the article did not declare. Each sentence written to correct one of them is checked here against the file
    that supports it.
    """
    c.section = "corrections after the review (D48)"

    # --- the primary comparison on four folds, and its margin beside the margins of the other comparisons
    source = rel(REPORT / "per_fold.csv")
    dice = test_dice_all()
    left_out = {
        fold: paired_fold_difference(np.delete(dice["celo2"], fold), np.delete(dice["adamw"], fold))
        for fold in range(len(dice["celo2"]))
    }
    c.says(
        "without fold~0, whose validation score selected the learning rates "
        rf"(${s(left_out[0]['mean'])}$, $[{s(left_out[0]['lo'])}, {s(left_out[0]['hi'])}]$), and it includes zero "
        "without fold~3 or without fold~4",
        source,
    )
    c.holds(
        [fold for fold, d in left_out.items() if d["lo"] < 0 < d["hi"]] == [3, 4],
        "on four folds the primary interval includes zero exactly when fold 3 or fold 4 is left out",
        source,
    )
    pairs = {
        "primary": ("celo2", "adamw"),
        "ELO-Celo2 - AdamW": (ELO, "adamw"),
        "ELO-Celo2 - Celo2": (ELO, "celo2"),
        "Quant-ELO-Celo2 - ELO-Celo2": (QUANT, ELO),
        "Quant-ELO-Celo2 - AdamW": (QUANT, "adamw"),
    }
    widen = {}  # the factor by which an interval that excludes zero must widen to reach it
    for name, (a, b) in pairs.items():
        d = paired_fold_difference(dice[a], dice[b])
        if not d["lo"] < 0 < d["hi"]:
            widen[name] = abs(d["mean"]) / ((d["hi"] - d["lo"]) / 2)
    c.holds(
        len(widen) == 4 and min(widen, key=widen.get) == "primary" and widen["primary"] < 1.2,
        "of the four intervals that exclude zero the primary one has the narrowest margin: a fifth wider, it "
        "would include zero",
        source,
    )
    c.says(
        "Of the four intervals that exclude zero, this one does so by the narrowest margin: it would include zero "
        "if it were a fifth wider",
        source,
    )

    # --- the five intervals with a Bonferroni adjustment for five comparisons (a note of the table of differences)
    adjusted = {
        name: paired_fold_difference(dice[a], dice[b], confidence=1 - 0.05 / len(pairs))
        for name, (a, b) in pairs.items()
    }
    c.holds(
        {name for name, d in adjusted.items() if not d["lo"] < 0 < d["hi"]}
        == {"ELO-Celo2 - AdamW", "ELO-Celo2 - Celo2"},
        "with a Bonferroni adjustment for five comparisons only the two intervals of ELO-Celo2 exclude zero",
        source,
    )
    c.says(
        "With a Bonferroni adjustment for five comparisons, only the two intervals of ELO-Celo2 would exclude zero",
        source,
    )

    # --- from validation to test
    val = {arm: float(np.mean([float(r["best_val_dice"]) for r in fold_runs()[arm]])) for arm in FOUR}
    drop = {arm: val[arm] - float(dice[arm].mean()) for arm in FOUR}
    others = [drop[arm] for arm in FOUR if arm != "celo2"]
    c.says(
        f"the mean score of Celo2 fell by {f(drop['celo2'])} and those of the other three optimizers by "
        f"{f(min(others))} to {f(max(others))}",
        rel(REPORT / "cv_validation.csv"),
    )

    # --- Quant-ELO-Celo2 against AdamW in macro Dice, by the computation of the primary quantity
    rows = sorted((r for r in read_csv(REPORT / "per_fold.csv") if r["fold"].isdigit()), key=lambda r: int(r["fold"]))
    macro = {arm: np.array([float(r["test/dice_mean"]) for r in rows if r["arm"] == arm]) for arm in (QUANT, "adamw")}
    d = paired_fold_difference(macro[QUANT], macro["adamw"])
    c.says(
        rf"its paired difference from AdamW was ${s(d['mean'])}$ with a 95\% interval of "
        rf"$[{s(d['lo'])}, {s(d['hi'])}]$",
        source,
    )
    c.holds(d["lo"] > 0, "in macro Dice the interval of Quant-ELO-Celo2 minus AdamW excludes zero", source)
    mean = {(r["arm"], r["metric"]): float(r["mean"]) for r in read_csv(REPORT / "metrics_summary.csv")}
    macro_gap = mean[("adamw", "test/dice_mean")] - mean[("celo2", "test/dice_mean")]
    c.says(f"and in macro Dice it was {f(macro_gap)}", rel(REPORT / "metrics_summary.csv"))

    # --- the learning-rate screen away from the best value
    source = rel(DATA / "training_runs.csv")
    scores = screen()
    highest = max(scores["celo2"])
    at_highest = [scores[arm][highest] for arm in ("celo2", ELO, QUANT)]
    c.says(
        f"to {at_highest[0]:.2f}, {at_highest[1]:.2f} and {at_highest[2]:.2f} at ${lr_tex(highest)}$",
        source,
    )
    c.holds(
        math.isclose(math.log10(max(scores["adamw"]) / min(scores["adamw"])), 2),
        "AdamW was run over two decades of learning rate",
        source,
    )
    c.says("as AdamW did over two", source)

    # --- cost: the isolated update against the time added to a step, and the cost of determinism
    bench = {r["arm"]: float(r["update_ms_mean"]) for r in read_csv(DATA / "bench.csv")}
    minutes = durations()
    in_run = (minutes["celo2"].mean() - minutes["adamw"].mean()) * 60_000 / config()["train"]["max_steps"]
    c.says(f"({in_run:.0f} against {bench['celo2'] - bench['adamw']:.0f}~ms for Celo2)", rel(DATA / "bench.csv"))
    c.recorded(MACHINE, "| AdamW, `highest` (fp32) | 704 ms | 116 ms |")
    c.says("a full AdamW step took 704~ms with them and 116~ms without", rel(MACHINE))
    c.holds(config()["train"]["deterministic"] is True, "the runs used deterministic GPU operations", rel(CONFIG))

    # --- the learning rate of the one-axis parameters, arm by arm
    cfg, best = config(), best_lr()
    one_axis = {arm: cfg[f"optim.{arm}"]["mult_1d"] * best[arm] for arm in ("celo2", ELO, QUANT)}
    c.holds(
        math.isclose(one_axis["celo2"] / best["adamw"], 1 / 10)
        and math.isclose(one_axis["celo2"] / one_axis[ELO], 1 / 20)
        and math.isclose(one_axis[ELO], one_axis[QUANT]),
        "the one-axis parameters of the Celo2 arm had a tenth of the rate of the AdamW arm and a twentieth of that "
        "of the two ELO arms",
        rel(CONFIG),
    )
    c.says(
        "trained at a tenth of the learning rate they had in the AdamW arm and at a twentieth of the one they had "
        "in the two ELO arms",
        rel(CONFIG),
    )
    c.holds(
        math.isclose(one_axis[ELO] / best["adamw"], 2),
        "weight decay times learning rate is twice that of AdamW on the one-axis parameters of the ELO arms",
        rel(CONFIG),
    )
    c.says("on the one-axis parameters of the two ELO arms it was twice that of AdamW", rel(CONFIG))
    c.recorded(RESEARCH, "mult_1d: float = 20.0")  # the authors' own example, read on 2026-11-21
    c.says("sets the factor to 20 by default", rel(RESEARCH))
    c.says("a Celo2 arm with the learning-rate factor of 20 for its one-axis parameters", rel(RESEARCH))

    # --- the outputs of the update network that do not enter the update
    theta = celo2_optax.Celo2Transformation().init_meta_params(jax.random.PRNGKey(0))["ff_mod_stack"]["~"]
    code = inspect.getsource(celo2_optax)
    (output_weights,) = [w for w in theta.values() if w.ndim == 2 and w.shape[1] == 3]
    unused = (output_weights.shape[0] + 1) * (output_weights.shape[1] - 1)  # weights and bias of two outputs
    c.holds(
        "direction = o[..., 0]" in code and "exp_mult=0.0" in code,
        "the direction is the first output and the second is multiplied by zero in the exponent",
        "celo2_optax",
    )
    c.says(
        f"so {unused} of its {sum(w.size for w in theta.values())} weights have no effect",
        "celo2_optax",
    )

    # --- the thresholds of the links between similar photographs
    data = cfg["data"]
    c.says(f"(a Hamming distance of at most {data['phash_max_distance']})", rel(CONFIG))
    c.says(f"(a cosine of at least {data['feature_min_cosine']:.2f})", rel(CONFIG))
    c.says(
        f"(identifiers at most {n(data['flickr_max_id_gap'])} apart, together with a feature cosine of at least "
        f"{data['flickr_min_cosine']:.2f})",
        rel(CONFIG),
    )

    # --- the meta-training of Quant-ELO-Celo2
    record_path = REPO / "metatrain" / "runs" / "quant_elo_celo2" / "record.json"
    record = json.loads(record_path.read_text())
    moved = record["weights"]["largest_change_of_a_value_between_steps_2_and_100000"]
    c.says(
        "that of an offset, which adds to the same rotation inside the encoding, "
        f"{moved['q_offset']:.2f}, and that of a scale {moved['q_scale']:.2f}",
        rel(record_path),
    )
    c.holds(
        record["elo_commit"].startswith("f6744c9"), "the meta-training used the ELO code at f6744c9", rel(record_path)
    )
    c.says(r"ELO code at commit \texttt{f6744c9}", rel(record_path))
    by_task = REPO / "docs" / "findings" / "2026-11-17-quant-elo-celo2-metatraining.md"
    c.recorded(by_task, "| MNIST | 0.343 / 0.894 | 0.342 / 0.894 | 0.296 / 0.907 |")
    c.recorded(by_task, "| SVHN | 1.175 / 0.652 | 1.187 / 0.649 | 1.302 / 0.616 |")
    c.says("from MNIST (0.894 against 0.907, in the same order) to SVHN (0.652 against 0.616)", rel(by_task))
    layer = (REPO / "src" / "quantlo" / "transformation.py").read_text()
    c.holds(
        '"q_offset": jnp.zeros' in layer and '"q_theta": hk.initializers.RandomUniform(-math.pi, math.pi)' in layer,
        "the offsets start at zero and the angles uniform in [-pi, pi]",
        "src/quantlo/transformation.py",
    )
    c.says(r"the angles uniform in $[-\pi, \pi]$, the offsets at zero", "src/quantlo/transformation.py")
    c.holds(
        5.5 <= config()["train"]["max_steps"] / 2000 <= 6.5,
        "a segmentation run is about six times as long as the check of 2,000 steps",
        rel(CONFIG),
    )
    c.says("in runs about six times as long", rel(CONFIG))

    # --- what the meta-training changed in the quantum layer (metatrain/what_moved.py, written into record.json)
    changed = record["what_the_meta_training_changed"]
    reset = changed["output_change_when_reset_to_initial"]
    c.holds(
        reset["angles only"] < reset["scales and offsets"] / 5,
        "putting back the trainable angles changes the layer far less than putting back the scales and offsets",
        rel(record_path),
    )
    c.holds(
        math.isclose(changed["largest_change"]["angles"], moved["q_theta"], abs_tol=5e-4),
        "the analysis script and the record agree on the largest change of an angle",
        rel(record_path),
    )
    c.says(
        f"changed the outputs of the layer by {reset['angles only']:.2f} on average, and putting back the scales "
        f"and offsets changed them by {reset['scales and offsets']:.2f}, as much as the whole meta-training "
        f"({reset['everything']:.2f})",
        rel(record_path),
    )
    c.says(r"$R_Y(\theta_j) R_Y(a_j) = R_Y(a_j + \theta_j)$", "src/quantlo/layer.py")
    gates = quantlo.layer.gate_sequence()

    def next_gate_on(position: int) -> quantlo.layer.Gate:
        """The first gate after ``position`` that acts on the qubit of the gate at ``position``."""
        qubit = gates[position].qubits[0]
        return next(g for g in gates[position + 1 :] if qubit in g.qubits)

    c.holds(
        all(
            next_gate_on(i).kind == "train" and next_gate_on(i).slot == g.slot and next_gate_on(i).round == g.round
            for i, g in enumerate(gates)
            if g.kind == "encode"
        ),
        "on every qubit the trainable rotation is the next gate after the encoded rotation, so the two add up",
        "src/quantlo/layer.py",
    )
    c.says(
        "Quant-ELO-Celo2 was behind ELO-Celo2 on all five folds only from step 8,750 on", rel(OUT / "convergence.csv")
    )

    # --- the pilot that preceded the protocol
    c.recorded(DECISIONS, "the pilot runs are not reported")
    c.says("one pilot run of each of the two had been made on another dataset", rel(DECISIONS))


# ------------------------------------------------------------------------------ the LaTeX source itself


def check_source(c: Checks, tex: str) -> None:
    c.section = "LaTeX source"
    source = rel(PAPER / "main.tex")
    c.holds(tex.isascii(), "main.tex is ASCII only", source)

    bibliography = set(re.findall(r"^@\w+\{([^,\s]+),", (PAPER / "refs.bib").read_text(), re.M))
    cited = {key.strip() for group in re.findall(r"\\cite\{([^}]*)\}", tex) for key in group.split(",")}
    c.holds(cited <= bibliography, f"every cited key is in refs.bib (missing: {sorted(cited - bibliography)})", source)
    c.holds(
        bibliography <= cited,
        f"every entry of refs.bib is cited (unused: {sorted(bibliography - cited)})",
        rel(PAPER / "refs.bib"),
    )

    # BibTeX has no comment character inside an entry. A "%" after the key or between two fields makes it
    # skip the rest of the entry, and the reference is then printed without author or title. The first
    # compile of the article lost eight references this way; the build check below would also notice it,
    # but only after a compile.
    entries = re.findall(r"^@\w+\{.*?^\}", (PAPER / "refs.bib").read_text(), re.M | re.S)
    commented = sorted(entry[: entry.index(",")].split("{")[1] for entry in entries if re.search(r"(?<!\\)%", entry))
    c.holds(
        len(entries) == len(bibliography),
        "every entry of refs.bib ends with a closing brace on a line of its own",
        rel(PAPER / "refs.bib"),
    )
    c.holds(
        not commented, f"no entry of refs.bib contains a % comment (found in: {commented})", rel(PAPER / "refs.bib")
    )

    # The title and the author that a PDF reader shows (the document properties) do not come from \title and
    # \author: hyperref writes them from pdftitle and pdfauthor. The first compile left both empty. They are
    # typed twice in main.tex, so the two copies are compared here.
    plain = without_comments(tex)
    title = re.search(r"\\title\{(.*?)\}\s*\\author", plain, re.S)
    names = re.findall(r"\\IEEEauthorblockN\{([^}]*)\}", plain)  # every author, in order
    pdf_title = re.search(r"pdftitle=\{([^}]*)\}", plain)
    pdf_author = re.search(r"pdfauthor=\{([^}]*)\}", plain)
    c.holds(
        bool(title and pdf_title) and collapse(pdf_title.group(1)) == collapse(title.group(1).replace(r"\\", " ")),
        "the title in the properties of the PDF (pdftitle) is the title of the article",
        source,
    )
    c.holds(
        bool(names and pdf_author) and collapse(pdf_author.group(1)) == collapse(", ".join(names)),
        "the authors in the properties of the PDF (pdfauthor) are the authors of the article, in order",
        source,
    )

    labels = re.findall(r"\\label\{([^}]*)\}", tex)
    referenced = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", tex))
    c.holds(len(labels) == len(set(labels)), "no label is defined twice", source)
    c.holds(
        referenced <= set(labels), f"every reference has a label (missing: {sorted(referenced - set(labels))})", source
    )
    floats = {label for label in labels if label.startswith(("tab:", "fig:"))}
    c.holds(
        floats <= referenced, f"every table and figure is cited in the text ({sorted(floats - referenced)})", source
    )

    for name in re.findall(r"\\input\{([^}]*)\}", tex):
        c.holds((PAPER / f"{name}.tex").is_file(), f"\\input file {name}.tex exists", source)
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex):
        c.holds((PAPER / name).is_file(), f"figure file {name} exists", source)


def check_tables_are_current(c: Checks) -> None:
    """The files in ``paper/tables/`` must be what ``tables.py`` writes from today's result files."""
    c.section = "generated tables"
    import tables  # the sibling script; imported here because importing it is only needed for this check

    with tempfile.TemporaryDirectory() as tmp:
        committed, tables.OUT = tables.OUT, Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tables.main()
        finally:
            tables.OUT = committed
        fresh = sorted(Path(tmp).glob("*.tex"))
        c.holds(
            len(fresh) == len(list(committed.glob("*.tex"))),
            "paper/tables/ has no table tables.py does not write",
            "tables.py",
        )
        for path in fresh:
            current = committed / path.name
            c.holds(
                current.is_file() and current.read_text() == path.read_text(),
                f"paper/tables/{path.name} is up to date (run tables.py)",
                "paper/analysis/tables.py",
            )


# ------------------------------------------------------------------------------------- the last build


def check_build(c: Checks) -> str:
    """If the article was compiled after its last change, LaTeX and BibTeX must have had nothing to report.

    The checks above read the source; some defects only show when it is compiled (a reference BibTeX could
    not parse, a table wider than its column, a font the engine replaced). The build products are not
    committed, so this check runs only where a build exists and is newer than the source. It returns one
    line that says whether it ran.
    """
    c.section = "last build"
    log, blg = PAPER / "main.log", PAPER / "main.blg"
    sources = [PAPER / "main.tex", PAPER / "refs.bib", *sorted((PAPER / "tables").glob("*.tex"))]
    if not (log.is_file() and blg.is_file()):
        return "no build log in paper/ (compile with the logs kept, see paper/README.md): build checks skipped"
    if min(log.stat().st_mtime, blg.stat().st_mtime) < max(path.stat().st_mtime for path in sources):
        return "the build in paper/ is older than the source (compile again): build checks skipped"

    bibtex, latex = blg.read_text(errors="replace"), log.read_text(errors="replace")
    problems = [line for line in bibtex.splitlines() if line.startswith(("Warning--", "I'm skipping", "I couldn't"))]
    c.holds(not problems, f"BibTeX read every reference without error or warning ({problems[:3]})", rel(blg))
    unresolved = re.findall(r"LaTeX Warning: (?:Citation|Reference) `([^']*)'", latex)
    c.holds(not unresolved, f"every citation and cross-reference was resolved ({sorted(set(unresolved))})", rel(log))
    overfull = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*", latex)
    c.holds(not overfull, f"no line or table is wider than its column (Overfull by {overfull} pt)", rel(log))
    replaced = sorted(set(re.findall(r"Font shape `([^']*)' undefined", latex)))
    c.holds(not replaced, f"no font was replaced by a default ({replaced[:4]})", rel(log))
    return "build checks ran on paper/main.log and paper/main.blg"


def main() -> None:
    tex = (PAPER / "main.tex").read_text()
    c = Checks(tex)
    check_primary(c)
    check_other_metrics(c)
    check_validation_and_ensembles(c)
    check_data(c)
    check_availability(c)
    check_model_and_optimizers(c)
    check_preprocessing_and_model(c)
    check_equations(c)
    check_literature_and_hardware(c)
    check_protocol(c)
    check_screen(c)
    check_convergence(c)
    check_cost(c)
    check_update_size(c)
    check_person_size(c)
    check_added_arm(c)
    check_fourth_arm(c)
    check_review_corrections(c)
    check_source(c, tex)
    check_tables_are_current(c)
    build = check_build(c)

    placeholders = re.findall(r"\\placeholder\{([^}]*)\}", c.tex)
    print(f"{c.passed} checks passed, {len(c.failed)} failed")
    print(f"Build: {build}")
    for failure in c.failed:
        print(f"  FAILED {failure}")
    if placeholders:
        print(f"{len(placeholders)} placeholders are left for the author:")
        for placeholder in placeholders:
            print(f"  [{placeholder}]")
    if c.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
