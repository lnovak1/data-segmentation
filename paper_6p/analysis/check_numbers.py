"""Check the six-page article against the result files: every number typed in ``paper_6p/main.tex``.

Run it from the repository root, after ``build.py`` and after compiling the article::

    uv run python paper_6p/analysis/check_numbers.py

The six-page article is a short version of the full one (``paper/main.tex``). The full article has its own
check, ``paper/analysis/check_numbers.py``, which rebuilds a fragment of each sentence from the result files
and looks for it in the text. This script runs the same checks on the short text and adds the rule that makes
them complete for it (``coverage.py``):

1. Every check of the full article is run on the short text. A fragment that is found counts as a passed
   check. A fragment that is not found is no failure here: the sentence was left out of the short version.
   The claims about the data (``holds``) and about the prose records (``recorded``) do not depend on the text
   and must all pass.
2. Many sentences were shortened, so the full fragment is gone but a part of it is still there.
   :data:`SHORTENED` lists those parts. Each must be in the short text *and* be a part of a fragment that the
   full check rebuilt from the result files, so its numbers are today's numbers. The few sentences that the
   short version words in its own way have their own checks (:func:`check_short_only`).
3. **Every number of the short text must stand inside a fragment that was found**, or be listed in
   :data:`ALLOWED` with the reason why it needs no check. A number that was edited, or typed into a sentence
   that no check knows, is reported.
4. The files that ``build.py`` writes are up to date: the table, and the references, which must be entries
   of the full article's ``refs.bib``, unchanged.
5. The source itself (ASCII, citations, labels, files) and, when the article was compiled after its last
   change, the build: nothing unresolved, no line wider than its column, and **at most six pages**.

It exits with status 1 if anything fails. Like the full check, it reads files only and is not part of the
test suite: it tests the article. The rule of item 3 is tested in ``tests/unit/test_short_paper_coverage.py``.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent  # paper_6p/
REPO = SHORT.parent
FULL = REPO / "paper"
MAX_PAGES = 6  # the limit of the venue for the text, references not counted, IEEE conference format (D52, D58)

sys.path.insert(0, str(HERE))
from coverage import body, collapse, uncovered  # noqa: E402  (the sibling module)


def load(path: Path, name: str) -> ModuleType:
    """Import a script of the repository by its path (the scripts are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


full = load(FULL / "analysis" / "check_numbers.py", "full_check")
build = load(HERE / "build.py", "short_build")

# Numbers of the short text that no result file can confirm, each with the reason.
ALLOWED = {
    "2017": "the name of the dataset, COCO 2017",
}


class ShortChecks(full.Checks):
    """The full article's checker, for a text that keeps only some of its sentences.

    ``says`` keeps every fragment the full check rebuilds (``rebuilt``), records the ones it finds in the
    text (``found``: they are what covers the numbers of the text) and counts the others as left out.
    ``shortened`` is for a part of a rebuilt fragment, ``says_here`` for a sentence of the short version
    only: for both, a fragment that is missing from the text is a failure.
    """

    def __init__(self, tex: str) -> None:
        super().__init__(tex)
        self.rebuilt: list[str] = []
        self.found: list[str] = []
        self.left_out = 0

    def says(self, fragment: str, source: str) -> None:
        self.rebuilt.append(collapse(fragment))
        if collapse(fragment) in self.tex:
            self.passed += 1
            self.found.append(fragment)
        else:
            self.left_out += 1

    def shortened(self, part: str) -> None:
        """``part`` must be in the short text and be a part of a fragment rebuilt from the result files."""
        part = collapse(part)
        in_text = part in self.tex
        current = any(part in fragment for fragment in self.rebuilt)
        self._record(in_text, f"the text does not say: {part}", "paper_6p/main.tex")
        self._record(
            current,
            f"no fragment rebuilt from the results contains: {part}",
            "paper/analysis/check_numbers.py (the numbers changed, or the full check no longer builds this sentence)",
        )
        if in_text and current:
            self.found.append(part)

    def says_here(self, fragment: str, source: str) -> None:
        ok = collapse(fragment) in self.tex
        self._record(ok, f"the text does not say: {collapse(fragment)}", source)
        if ok:
            self.found.append(fragment)


FULL_CHECKS = (
    "check_primary",
    "check_other_metrics",
    "check_validation_and_ensembles",
    "check_data",
    "check_availability",
    "check_model_and_optimizers",
    "check_preprocessing_and_model",
    "check_equations",
    "check_literature_and_hardware",
    "check_protocol",
    "check_screen",
    "check_convergence",
    "check_cost",
    "check_update_size",
    "check_person_size",
    "check_added_arm",
    "check_fourth_arm",
    "check_review_corrections",
)


# Parts of sentences of the full article that the short version keeps. Each is checked by ``shortened``.
SHORTENED = (
    # related work: what the ELO paper reports
    r"accuracies of 75.81\%, 75.76\% and 76.11\% for AdamW, Celo2 and ELO-Celo2 with the ResNet-50",
    # data and model
    "The long side of an image is resized to 512 pixels",
    r"the image is padded to $512 \times 512$",
    # the quantum-layer network and its meta-training
    "The first layer (30 features to 8 values, ReLU) and the output layer",
    "the mean of the checkpoints of the last 2,500 outer steps",
    # learning-rate screen
    "it scored lower at each of the six learning rates, by 0.0014 at the lowest and by 0.0281 at the highest",
    # test accuracy: the secondary analysis (the bootstrap of the fold ensembles), put back by the review of D62
    r"difference of $-0.0019$ has a bootstrap 95\% interval of $[-0.0039, +0.0000]$, which reaches zero",
    # convergence
    "step 8,750 on it was behind on all five folds, by 0.004 to 0.005",
    # cost
    r"One update of the 14.3~million parameters took $90.0 \pm 5.9$~ms with Celo2, $91.0 \pm 5.9$~ms with "
    r"ELO-Celo2, $245.4 \pm 2.9$~ms with Quant-ELO-Celo2 and $2.4 \pm 0.4$~ms with AdamW",
    r"a Celo2 run took $183.7 \pm 0.2$~min, an ELO-Celo2 run $184.6 \pm 0.6$~min, a Quant-ELO-Celo2 run "
    r"$216.2 \pm 0.5$~min and an AdamW run $170.6 \pm 1.0$~min, that is 7.7\%, 8.2\% and 26.7\% more, or 63, 67 "
    "and 219~ms per step",
)


def check_shortened(c: ShortChecks) -> None:
    c.section = "shortened sentences"
    for part in SHORTENED:
        c.shortened(part)


def check_short_only(c: ShortChecks) -> None:
    """The sentences that the short version words differently from the full article.

    Each fragment is rebuilt from the same sources as the full check; here a missing fragment is a failure.
    """
    c.section = "sentences of the short version"
    # The caption of the table repeats the size of the test set.
    c.says_here(
        f"Test results of the five optimizers on the {full.n(full.manifest()['counts']['test'])} test images",
        full.rel(full.MANIFEST),
    )
    check_fifth_arm(c)


FIFTH = "quant_amp_elo_celo2"  # the second quantum-layer variant (D54 to D58); not in the full article
QUANT, ELO = full.QUANT, full.ELO


def test_dice_five() -> dict:
    """Test micro Dice of the five fold models of every optimizer, in fold order (the report's per-fold table)."""
    rows = [r for r in full.read_csv(full.REPORT / "per_fold.csv") if r["fold"].isdigit()]
    rows.sort(key=lambda r: int(r["fold"]))
    arms = (*full.FOUR, FIFTH)
    return {arm: full.np.array([float(r["test/dice_micro"]) for r in rows if r["arm"] == arm]) for arm in arms}


def check_fifth_arm(c: ShortChecks) -> None:
    """Quant-Amp-ELO-Celo2 (D54 to D58): every number the short text gives for it, from the result files."""
    import scipy.stats

    import quantamp.layer as amp_layer  # the circuit the arm ran
    from segstudy.stats import paired_fold_difference

    np, f, s = full.np, full.f, full.s
    c.section = "the fifth arm, Quant-Amp-ELO-Celo2"
    dice = test_dice_five()
    source = full.rel(full.REPORT / "per_fold.csv")

    def ms(arm: str, inline: bool = False) -> str:
        mean, sd = full.mean_sd(dice[arm])
        return f"${f(mean)} \\pm {f(sd)}$" if inline else f"{f(mean)} $\\pm$ {f(sd)}"

    # --- the abstract (no math in it: the IEEE conference template, D62)
    mean = {arm: full.mean_sd(dice[arm])[0] for arm in ("adamw", "celo2", ELO, QUANT, FIFTH)}
    c.says_here(
        f"The mean test micro Dice of five models was {f(mean['adamw'])} for AdamW, {f(mean['celo2'])} for Celo2, "
        f"{f(mean[ELO])} for ELO-Celo2, {f(mean[QUANT])} for Quant-ELO-Celo2 and {f(mean[FIFTH])} for "
        "Quant-Amp-ELO-Celo2",
        source,
    )
    d = {
        pair: paired_fold_difference(dice[pair[0]], dice[pair[1]])
        for pair in ((QUANT, ELO), (QUANT, "adamw"), (FIFTH, ELO), (FIFTH, "adamw"), (FIFTH, QUANT))
    }
    report = {
        (r["comparison"], r["fold"]): float(r["difference"])
        for r in full.read_csv(full.REPORT / "added_arms.csv")
        if r["difference"]
    }
    for (first, second), stats in d.items():  # the text's statistics are the report's
        for row, key in full.SUMMARY_ROWS.items():
            c.holds(
                full.math.isclose(report[f"{first} - {second}", row], stats[key], rel_tol=1e-9),
                f"the {row} of {first} - {second} is the report's",
                full.rel(full.REPORT / "added_arms.csv"),
            )
    qe, ae, aa, aq = d[QUANT, ELO], d[FIFTH, ELO], d[FIFTH, "adamw"], d[FIFTH, QUANT]
    source = full.rel(full.REPORT / "added_arms.csv")
    c.says_here(
        f"In the comparison planned for each, Quant-ELO-Celo2 was {f(-qe['mean'])} and Quant-Amp-ELO-Celo2 "
        f"{f(-ae['mean'])} below ELO-Celo2, both intervals below zero",
        source,
    )
    ca = paired_fold_difference(dice["celo2"], dice["adamw"])
    ea = paired_fold_difference(dice[ELO], dice["adamw"])
    c.says_here(
        f"Paired by fold, Celo2 was {f(-ca['mean'])} below AdamW and ELO-Celo2 was {f(ea['mean'])} above it, and "
        "both 95 percent confidence intervals excluded zero",
        full.rel(full.REPORT / "per_fold.csv"),
    )
    c.holds(
        ca["hi"] < 0 < ea["lo"],
        "the intervals of Celo2 - AdamW and ELO-Celo2 - AdamW both exclude zero",
        full.rel(full.REPORT / "per_fold.csv"),
    )
    c.holds(
        d[QUANT, "adamw"]["lo"] < 0 < d[QUANT, "adamw"]["hi"] and aa["lo"] < 0 < aa["hi"],
        "both variants' intervals against AdamW include zero",
        source,
    )
    c.holds(qe["hi"] < 0 and ae["hi"] < 0, "no gain from either layer: both planned intervals are below 0", source)

    # --- the circuit and its meta-training (Methods)
    record_path = full.REPO / "experiments" / "quant_amp" / "runs" / FIFTH / "record.json"
    record = full.json.loads(record_path.read_text())
    quant_record = full.json.loads((full.REPO / "metatrain" / "runs" / QUANT / "record.json").read_text())
    source = full.rel(record_path)
    values = record["trainable_values"]
    c.holds(
        amp_layer.N_QUBITS == 4 and values["quantum_layer"] == amp_layer.N_PARAMS,
        "the layer has four qubits and as many trainable values as the record says",
        "src/quantamp/layer.py",
    )
    c.says_here(f"padded with zeros to {2**amp_layer.N_QUBITS} entries", "src/quantamp/layer.py")
    c.says_here(
        f"The layer has {values['quantum_layer']} trainable values in place of {values['layer_replaced']}, and the "
        f"network {values['update_network']} in place of {values['elo_celo2_network']}",
        source,
    )
    c.says_here(f"in {record['run_seconds'] / 3600:.1f}~hours", source)
    six = "97500, 98000, 98500, 99000, 99500, 100000"
    c.holds(
        record["weights"]["chosen"] == "averaged" and six in record["weights"]["averaged"]["from"],
        "the mean of the same six checkpoints is used",
        source,
    )
    c.recorded(full.REPO / "metatrain" / "runs" / QUANT / "record.json", six)  # Quant-ELO-Celo2's six
    theta = full.config()[f"optim.{FIFTH}"]["theta_sha256"]  # the converted file the arm ran (D56)
    c.recorded(full.DECISIONS, theta)
    c.recorded(full.DECISIONS, record["weights"]["averaged"]["sha256"])
    evaluation, quant_evaluation = record["evaluation"], quant_record["evaluation"]
    c.says_here(
        f"its mean test accuracy was {evaluation['averaged']['test_accuracy']:.3f}, against "
        f"{quant_evaluation['averaged']['test_accuracy']:.3f} for Quant-ELO-Celo2 and "
        f"{quant_evaluation['elo_celo2_published']['test_accuracy']:.3f} for the published ELO-Celo2 weights, and "
        f"{evaluation['untrained']['test_accuracy']:.3f} before meta-training",
        f"{source}; metatrain/runs/{QUANT}/record.json",
    )
    moved = record["weights"]["largest_change_of_a_value_between_steps_2_and_100000"]["q_theta"]
    c.says_here(f"by at most {moved:.3f}~rad", source)
    c.says_here(
        f"The layer of Quant-Amp-ELO-Celo2 has {values['quantum_layer']} trainable values where the others have "
        f"{values['layer_replaced']}",
        source,
    )
    c.says_here(f"the number of trainable values, {values['layer_replaced']} and {values['quantum_layer']}", source)

    # --- the learning-rate screen
    runs = full.read_csv(full.DATA / "training_runs.csv")
    source = full.rel(full.DATA / "training_runs.csv")
    screen = [r for r in runs if r["stage"] == "screen"]
    c.says_here(f"All {len(screen)} runs of the screens finished without a nonfinite loss", source)
    learned = ("celo2", ELO, QUANT, FIFTH)
    scores = {arm: {float(r["lr"]): float(r["best_val_dice"]) for r in screen if r["arm"] == arm} for arm in learned}
    c.holds(
        all(max(scores[arm], key=scores[arm].get) == 1e-5 and scores[arm][3e-6] < scores[arm][1e-5] for arm in learned),
        "the four learned optimizers had their best rate at 1e-5, and 3e-6 scored lower for each",
        source,
    )
    at_top = ", ".join(f"{scores[arm][1e-3]:.2f}" for arm in learned[:-1]) + f" and {scores[FIFTH][1e-3]:.2f}"
    c.says_here(f"their validation score fell, to {at_top} at $10^{{-3}}$", source)

    # --- the test result (Results)
    source = full.rel(full.REPORT / "per_fold.csv")
    summary = {(r["arm"], r["metric"]): r for r in full.read_csv(full.REPORT / "metrics_summary.csv")}
    arms = (*full.FOUR, FIFTH)
    c.holds(
        max(arms, key=lambda arm: float(summary[arm, "test/dice_micro"]["mean"])) == ELO
        and min(arms, key=lambda arm: float(summary[arm, "test/dice_micro"]["sd"])) == ELO,
        "ELO-Celo2 has the highest mean and the smallest spread of the five optimizers",
        full.rel(full.REPORT / "metrics_summary.csv"),
    )
    c.says_here(
        "the highest mean and the smallest spread of the five optimizers", full.rel(full.REPORT / "metrics_summary.csv")
    )
    behind = dice[ELO] - dice[FIFTH]
    c.holds(bool((behind > 0).all()), "Quant-Amp-ELO-Celo2 was behind ELO-Celo2 on all five folds", source)
    c.says_here(
        f"Quant-Amp-ELO-Celo2 reached a test micro Dice of {ms(FIFTH, inline=True)}. In the comparison planned for "
        f"it, it was behind ELO-Celo2 on all five folds, by {f(behind.min())} to {f(behind.max())}, with a mean "
        f"paired difference of ${s(ae['mean'])}$, $s_d = {f(ae['sd'])}$ and a 95\\% interval of "
        f"$[{s(ae['lo'])}, {s(ae['hi'])}]$",
        source,
    )
    above = int((dice[FIFTH] > dice[QUANT]).sum())
    below = int((dice[FIFTH] < dice[QUANT]).sum())
    c.holds(above == 3 and below == 2, "three folds above Quant-ELO-Celo2, two below", source)
    ahead_of_adamw = int((dice[FIFTH] > dice["adamw"]).sum())
    c.holds(ahead_of_adamw == 4, "Quant-Amp-ELO-Celo2 was ahead of AdamW on four folds", source)
    c.says_here(
        f"Against AdamW its mean paired difference was ${s(aa['mean'])}$, $s_d = {f(aa['sd'])}$ "
        f"($[{s(aa['lo'])}, {s(aa['hi'])}]$), ahead on four folds; against Quant-ELO-Celo2 it was ${s(aq['mean'])}$, "
        f"$s_d = {f(aq['sd'])}$ ($[{s(aq['lo'])}, {s(aq['hi'])}]$), with three folds above and two below",
        source,
    )
    c.holds(aq["lo"] < 0 < aq["hi"], "the interval of Quant-Amp-ELO-Celo2 - Quant-ELO-Celo2 includes zero", source)
    c.holds(
        bool((dice[ELO] - dice[QUANT] > 0).all()) and bool((behind > 0).all()),
        "both variants were below ELO-Celo2 on every fold",
        source,
    )
    c.says_here(
        f"Quant-ELO-Celo2 and Quant-Amp-ELO-Celo2 were {f(-qe['mean'])} and {f(-ae['mean'])} Dice below ELO-Celo2 on "
        "the test set, on every fold",
        source,
    )
    below_quant = -record["evaluation"]["paired_by_seed"]["mean_quant_amp_minus_quant_elo_celo2"]
    c.says_here(
        f"the number of trainable values, {values['layer_replaced']} and {values['quantum_layer']}; their "
        f"difference, not planned, was ${s(aq['mean'])}$ ($[{s(aq['lo'])}, {s(aq['hi'])}]$), with no margin of "
        f"equivalence set, and on the meta-training tasks Quant-Amp-ELO-Celo2 had scored {below_quant:.3f} below "
        "Quant-ELO-Celo2",
        f"{source}; {full.rel(record_path)}",
    )

    # --- cost (a run, from the same table as the others)
    minutes = {arm: np.array([float(r["minutes"]) for r in runs if r["arm"] == arm]) for arm in ("adamw", FIFTH)}
    mean, sd = full.mean_sd(minutes[FIFTH])
    more = mean / minutes["adamw"].mean() - 1
    per_step = (mean - minutes["adamw"].mean()) * 60_000 / full.config()["train"]["max_steps"]
    source = full.rel(full.DATA / "training_runs.csv")
    c.says_here(
        f"a Quant-Amp-ELO-Celo2 run took ${mean:.1f} \\pm {sd:.1f}$~min, {100 * more:.1f}\\% or {per_step:.0f}~ms per "
        "step more than AdamW",
        source,
    )
    # --- the conclusion (shortened in D62: the intervals of the abstract's comparisons, the cost of each)
    cost = {r["quantity"]: r for r in full.read_csv(full.OUT / "cost.csv")}["run duration mean (min)"]
    over = {arm: 100 * (float(cost[arm]) / float(cost["adamw"]) - 1) for arm in (ELO, QUANT)}
    c.says_here(
        f"AdamW was ahead of Celo2 by {f(-ca['mean'])} test micro Dice in the comparison fixed in advance "
        f"($[{s(ca['lo'])}, {s(ca['hi'])}]$), and ELO-Celo2, added later, was ahead of AdamW by {f(ea['mean'])} "
        f"($[{s(ea['lo'])}, {s(ea['hi'])}]$), at {over[ELO]:.1f}\\% more time per run",
        f"{full.rel(full.REPORT / 'per_fold.csv')}; {full.rel(full.OUT / 'cost.csv')}",
    )
    c.says_here(
        f"they were {f(-qe['mean'])} and {f(-ae['mean'])} behind it, at {over[QUANT]:.1f}\\% and "
        f"{100 * more:.1f}\\% more time per run than AdamW",
        f"{full.rel(full.REPORT / 'added_arms.csv')}; {source}",
    )

    # --- the secondary analysis: the paired bootstrap of the fold ensembles (Results, D62)
    boot = {
        tuple(part.removesuffix("_ensemble") for part in r["comparison"].split(",")[0].split(" - ")): r
        for r in full.read_csv(full.REPORT / "bootstrap.csv")
    }
    ends = {pair: (float(r["lo"]), float(r["hi"])) for pair, r in boot.items()}
    c.holds(
        ends["celo2", "adamw"][0] < 0 <= round(ends["celo2", "adamw"][1], 4),
        "the bootstrap interval of the Celo2 and AdamW ensembles reaches zero",
        full.rel(full.REPORT / "bootstrap.csv"),
    )
    (q_lo, q_hi), (a_lo, a_hi) = ends[QUANT, "adamw"], ends[FIFTH, "adamw"]
    c.says_here(
        f"the bootstrap intervals, $[{s(q_lo)}, {s(q_hi)}]$ and $[{s(a_lo)}, {s(a_hi)}]$, lie above zero and the "
        "intervals over folds include it",
        full.rel(full.REPORT / "bootstrap.csv"),
    )
    c.holds(q_lo > 0 and a_lo > 0, "both variants' bootstrap intervals against AdamW lie above zero", source)

    # --- convergence of the two variants against ELO-Celo2 (Fig. 2b)
    history = full.read_csv(full.DATA / "validation_history.csv")
    score = {(r["arm"], float(r["step"]), r["fold"]): float(r["val_dice_micro"]) for r in history}
    steps = sorted({step for _, step, _ in score})
    folds = sorted({fold for _, _, fold in score})

    def gaps(arm: str, step: float) -> list[float]:
        return [score[arm, step, fold] - score[ELO, step, fold] for fold in folds]

    c.holds(
        all(abs(np.mean(gaps(QUANT, step))) < 0.0005 for step in (2500.0, 3750.0)),
        "Quant-ELO-Celo2's mean validation gap to ELO-Celo2 is below 0.0005 at steps 2,500 and 3,750",
        full.rel(full.DATA / "validation_history.csv"),
    )
    c.says_here("Quant-ELO-Celo2 was within 0.0005 of it at steps 2,500 and 3,750", "validation_history.csv")
    behind_from = min(
        step for step in steps if all(g < 0 for later in steps if later >= step for g in gaps(FIFTH, later))
    )
    c.says_here(
        f"Quant-Amp-ELO-Celo2 was behind on all five folds from step {behind_from:,.0f} on", "validation_history.csv"
    )
    lrs = [float(r["lr"]) for r in runs if r["arm"] == FIFTH and r["stage"] == "screen"]
    c.says_here(
        f"over {full.math.log10(max(lrs) / min(lrs)):.1f} decades of learning rate, without a nonfinite loss",
        full.rel(full.DATA / "training_runs.csv"),
    )

    # --- the number of comparisons, and the Bonferroni note (Limitations)
    primary = [float(r["difference"]) for r in full.read_csv(full.REPORT / "primary.csv") if r["fold"].isdigit()]
    pairs = {("celo2", "adamw"): np.array(primary)}
    for r in full.read_csv(full.REPORT / "added_arms.csv"):
        if r["fold"].isdigit():
            pairs.setdefault(tuple(r["comparison"].split(" - ")), []).append(float(r["difference"]))
    pairs = {pair: np.array(values) for pair, values in pairs.items()}
    t = scipy.stats.t.ppf(1 - 0.05 / (2 * len(pairs)), len(primary) - 1)  # Bonferroni: 95% over all the pairs
    excluding = sorted(
        pair for pair, values in pairs.items() if abs(values.mean()) > t * values.std(ddof=1) / np.sqrt(len(values))
    )
    c.holds(len(pairs) == 8, "eight comparisons are reported", source)
    c.holds(
        excluding == [(ELO, "adamw"), (ELO, "celo2")],
        "with a Bonferroni adjustment for eight comparisons only the two intervals of ELO-Celo2 exclude zero",
        full.rel(full.REPORT / "added_arms.csv"),
    )
    c.says_here(
        "Eight comparisons are reported on one test set where one was planned at the start and one before the runs "
        "of each variant, without adjustment. With a Bonferroni adjustment for eight comparisons, only the two "
        "intervals of ELO-Celo2 would exclude zero",
        full.rel(full.REPORT / "added_arms.csv"),
    )
    check_revised_sentences(c)


def check_revised_sentences(c: ShortChecks) -> None:
    """Sentences of the full article that the review of 2026-12-05 rewrote in the short version (D59)."""
    f = full.f
    c.section = "sentences revised after the review of 2026-12-05"
    # the layer that the circuit replaces: ELO-Celo2's second hidden layer, 8 to 8 with a bias
    c.says_here(
        f"which maps 8 values to 8 values with {8 * 8 + 8} values ({8 * 8} weights and 8 biases)", "celo2_optax"
    )
    tests = full.REPO / "tests" / "unit" / "test_qlayer.py"
    text = tests.read_text()
    c.holds(
        "def test_matches_dense_matrices" in text
        and "def test_matches_pennylane" in text
        and text.count("atol=1e-5") >= 2,
        "the tests compare the simulator with dense matrices and with PennyLane to within 1e-5",
        full.rel(tests),
    )
    c.says_here("and explicit gate matrices to within $10^{-5}$", full.rel(tests))
    record_path = full.REPO / "metatrain" / "runs" / QUANT / "record.json"
    record = full.json.loads(record_path.read_text())
    source = full.rel(record_path)
    floor = record["evaluation"]["untrained_step2"]
    c.holds("CIFAR-10 diverges" in floor["note"], "the network before meta-training diverged on CIFAR-10", source)
    c.says_here(
        f"gave {floor['test_accuracy']:.3f} for the same network before meta-training, where uniform guessing gives "
        "0.10; on CIFAR-10 it diverged",
        source,
    )
    changed = record["what_the_meta_training_changed"]
    largest, reset = changed["largest_change"], changed["output_change_when_reset_to_initial"]
    c.says_here(f"The largest change of a trainable angle over meta-training was {f(largest['angles'], 2)}~rad", source)
    c.says_here(
        f"The offsets and the scales moved more, by up to {f(largest['offsets'], 2)} and {f(largest['scales'], 2)}, "
        "and through the encoding the rotation of a qubit at $h = 0$ changed by up to "
        f"{f(largest['rotation_at_h0'], 2)}~rad",
        source,
    )
    c.says_here(
        f"changed the outputs of the layer by {f(reset['angles only'], 2)} on average, and putting back the scales and "
        f"offsets changed them by {f(reset['scales and offsets'], 2)}, as much as putting back the whole layer "
        f"({f(reset['everything'], 2)})",
        source,
    )
    # The Hadamard gates of the amplitude layer are a change of angles (Section III-D, D62): the layer equals
    # the same circuit without them at the angles -theta - pi/2.
    import jax.numpy as jnp
    import pennylane as qml

    import quantamp.layer as amp

    @qml.qnode(qml.device("default.qubit", wires=amp.N_QUBITS), interface="jax")
    def without_hadamards(state, theta):
        qml.StatePrep(state, wires=range(amp.N_QUBITS), validate_norm=False)
        for q in range(amp.N_QUBITS):
            qml.RY(theta[q], wires=q)
        for control, target in amp.RING:
            qml.CNOT(wires=[control, target])
        singles = [qml.expval(qml.PauliZ(q)) for q in range(amp.N_QUBITS)]
        return singles + [qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)) for a, b in amp.RING]

    state = amp.load_amplitudes(jnp.array([[0.3, 1.2, 0.0, 2.5, 0.7, 0.1, 1.9, 0.4]]))
    theta = jnp.array([0.4, -1.3, 2.2, -2.9])
    difference = jnp.abs(
        jnp.stack(amp.circuit(state, theta)) - jnp.stack(without_hadamards(state, -theta - jnp.pi / 2))
    ).max()
    c.holds(
        float(difference) < 1e-5,
        "the amplitude layer equals the circuit without Hadamard gates at the angles -theta - pi/2",
        "src/quantamp/layer.py",
    )
    c.says_here(
        r"the layer equals one without Hadamard gates at the angles $-\theta_j - \pi/2$", "src/quantamp/layer.py"
    )
    # The ELO-Celo2 weights were pinned after the tag protocol-v1 (Data and Code Availability, D62).
    c.recorded(full.DECISIONS, "5508180")
    c.says_here(r"optimizer was added (commit \texttt{5508180})", full.rel(full.DECISIONS))


def check_coverage(c: ShortChecks, tex: str) -> None:
    c.section = "every number is checked"
    missing = uncovered(body(tex), c.found, ALLOWED)
    c.holds(
        not missing,
        f"every number of the text stands inside a checked fragment (not covered: {missing})",
        "paper_6p/main.tex",
    )


def check_generated_files(c: ShortChecks) -> None:
    c.section = "generated files"
    table = SHORT / "tables" / "summary.tex"
    c.holds(
        table.is_file() and table.read_text() == build.summary_text(),
        "paper_6p/tables/summary.tex is up to date (run build.py)",
        "paper_6p/analysis/build.py",
    )
    text, kept, _ = build.references_text()
    refs = SHORT / "refs.bib"
    c.holds(
        refs.is_file() and refs.read_text() == text,
        f"paper_6p/refs.bib holds the {kept} cited entries of paper/refs.bib, unchanged (run build.py)",
        "paper_6p/analysis/build.py",
    )
    for name in ("fig_circuit.pdf", "fig_training.pdf"):
        c.holds((SHORT / "figures" / name).is_file(), f"paper_6p/figures/{name} exists (run build.py)", "build.py")


def check_pages(c: ShortChecks) -> str:
    """The page limit, read from the last build (skipped when the build is older than the source).

    The limit counts the pages of the text, not those of the references (the author, 2026-12-05, D58): the
    page of the label ``text:end``, which ``main.tex`` sets after its last paragraph, must be at most
    :data:`MAX_PAGES`.
    """
    c.section = "page limit"
    log, aux = SHORT / "main.log", SHORT / "main.aux"
    sources = [SHORT / "main.tex", SHORT / "refs.bib", SHORT / "tables" / "summary.tex"]
    if not log.is_file() or log.stat().st_mtime < max(path.stat().st_mtime for path in sources):
        return "no build newer than the source: the page limit was not checked"
    pages = re.search(r"Output written on \S+ \((\d+) pages?", log.read_text(errors="replace"))
    end = re.search(r"\\newlabel\{text:end\}\{\{[^}]*\}\{(\d+)\}", aux.read_text()) if aux.is_file() else None
    c.holds(
        bool(end) and int(end.group(1)) <= MAX_PAGES,
        f"the text ends on page {MAX_PAGES} or before (it ends on page {end.group(1) if end else 'unknown'})",
        full.rel(aux),
    )
    return f"text on {end.group(1) if end else '?'} pages, {pages.group(1) if pages else '?'} with the references"


def main() -> None:
    tex = (SHORT / "main.tex").read_text()
    c = ShortChecks(tex)
    for name in FULL_CHECKS:
        getattr(full, name)(c)
    check_shortened(c)
    check_short_only(c)
    check_coverage(c, tex)
    check_generated_files(c)

    full.PAPER = SHORT  # the checks of the source and of the build read the article's folder
    full.check_source(c, tex)
    build_line = full.check_build(c)
    pages = check_pages(c)

    placeholders = re.findall(r"\\placeholder\{([^}]*)\}", c.tex)
    print(f"{c.passed} checks passed, {len(c.failed)} failed")
    print(f"{c.left_out} sentence fragments of the full article are not in the short version")
    print(f"Build: {build_line.replace('paper/', 'paper_6p/')}")
    print(f"Pages: {pages} (limit {MAX_PAGES})")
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
