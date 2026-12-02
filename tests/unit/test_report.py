"""The paired report only pairs runs that saw the same data (review I8), and adds ELO-Celo2 without touching
the primary Celo2 − AdamW comparison (D39)."""

import pytest

from segstudy.report import (
    ADDED,
    COLORS,
    COMPARISONS,
    LABELS,
    LINESTYLES,
    PRIMARY,
    check_paired_folds,
    label_offsets,
    pairwise_rows,
    report_arms,
)
from segstudy.stages import StageError

SAME = {"manifest_sha256": "m", "train_ids_sha256": "t", "val_ids_sha256": "v-a", "seed": "0"}


def test_report_refuses_arms_that_saw_different_validation_images(tracker, experiment):
    runs = {}
    for arm, val in (("celo2", "v-a"), ("adamw", "v-b")):
        rid = tracker.create_run(experiment, f"{arm}-fold0", tags={**SAME, "val_ids_sha256": val})
        runs[arm] = {0: rid}
    with pytest.raises(StageError, match="val_ids_sha256"):
        check_paired_folds(tracker, runs)
    tracker.set_tags(runs["adamw"][0], {"val_ids_sha256": "v-a"})
    check_paired_folds(tracker, runs)


def test_report_refuses_an_added_arm_that_saw_different_data(tracker, experiment):
    runs = {arm: {0: tracker.create_run(experiment, f"{arm}-fold0", tags=SAME)} for arm in ("celo2", "adamw")}
    runs["elo_celo2"] = {0: tracker.create_run(experiment, "elo-fold0", tags={**SAME, "train_ids_sha256": "other"})}
    with pytest.raises(StageError, match="train_ids_sha256"):
        check_paired_folds(tracker, runs)
    runs["elo_celo2"] = {1: tracker.create_run(experiment, "elo-fold1", tags=SAME)}
    with pytest.raises(StageError, match="different folds"):
        check_paired_folds(tracker, runs)


def test_the_primary_comparison_is_fixed_and_the_added_arm_is_compared_with_both():
    assert PRIMARY == ("celo2", "adamw") and ADDED == ("elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")
    assert COMPARISONS[:2] == (("elo_celo2", "adamw"), ("elo_celo2", "celo2"))  # ELO-Celo2's rows stay first


def test_the_planned_comparison_is_quant_minus_elo_celo2():  # D44
    assert COMPARISONS[2:4] == (("quant_elo_celo2", "elo_celo2"), ("quant_elo_celo2", "adamw"))
    assert LABELS["quant_elo_celo2"] == "Quant-ELO-Celo2"


def test_the_fifth_arm_is_compared_with_elo_celo2_first_and_changes_no_earlier_pair():  # D55
    """The planned comparison of Quant-Amp-ELO-Celo2 is the one with ELO-Celo2; the other two are descriptions.
    The pairs go at the end, so that every row of an earlier report keeps its place."""
    assert COMPARISONS[:4] == (
        ("elo_celo2", "adamw"),
        ("elo_celo2", "celo2"),
        ("quant_elo_celo2", "elo_celo2"),
        ("quant_elo_celo2", "adamw"),
    )
    assert COMPARISONS[4:] == (
        ("quant_amp_elo_celo2", "elo_celo2"),
        ("quant_amp_elo_celo2", "quant_elo_celo2"),
        ("quant_amp_elo_celo2", "adamw"),
    )
    arms = {"celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2"}
    assert set(LABELS) == set(COLORS) == set(LINESTYLES) == arms
    assert LABELS["quant_amp_elo_celo2"] == "Quant-Amp-ELO-Celo2" and len(set(COLORS.values())) == 5


def test_the_fourth_line_does_not_rely_on_colour_alone():
    """Yellow beside AdamW's orange is below the palette's floor for telling two colours apart, so the fourth
    arm's line is also dashed; the three lines of the published figure stay solid."""
    not_solid = {arm: style for arm, style in LINESTYLES.items() if style != "-"}
    assert set(not_solid) == {"quant_elo_celo2", "quant_amp_elo_celo2"}
    assert not_solid["quant_elo_celo2"] != not_solid["quant_amp_elo_celo2"]  # the two quantum arms are told apart
    assert set(LINESTYLES) == set(COLORS)


def _test_run(tracker, experiment, arm, status):
    rid = tracker.create_run(experiment, f"test/{arm}", tags={"job.stage": "test", "job.arm": arm})
    tracker.set_status(rid, status)


def test_an_added_arm_joins_the_report_only_once_its_test_evaluation_finished(tracker, experiment):
    for arm in PRIMARY:
        _test_run(tracker, experiment, arm, "FINISHED")
    assert report_arms(tracker, experiment) == ("celo2", "adamw")
    _test_run(tracker, experiment, "elo_celo2", "RUNNING")
    assert report_arms(tracker, experiment) == ("celo2", "adamw")
    _test_run(tracker, experiment, "elo_celo2", "FINISHED")
    assert report_arms(tracker, experiment) == ("celo2", "adamw", "elo_celo2")
    _test_run(tracker, experiment, "quant_elo_celo2", "FAILED")
    assert report_arms(tracker, experiment) == ("celo2", "adamw", "elo_celo2")
    _test_run(tracker, experiment, "quant_elo_celo2", "FINISHED")
    assert report_arms(tracker, experiment) == ("celo2", "adamw", "elo_celo2", "quant_elo_celo2")
    _test_run(tracker, experiment, "quant_amp_elo_celo2", "RUNNING")
    assert report_arms(tracker, experiment) == ("celo2", "adamw", "elo_celo2", "quant_elo_celo2")
    _test_run(tracker, experiment, "quant_amp_elo_celo2", "FINISHED")
    assert report_arms(tracker, experiment)[-1] == "quant_amp_elo_celo2" and len(report_arms(tracker, experiment)) == 5


def test_pairwise_rows_give_each_fold_and_the_interval_of_the_difference():
    dice = {"elo_celo2": [0.90, 0.92, 0.91], "adamw": [0.89, 0.90, 0.90], "celo2": [0.88, 0.90, 0.89]}
    rows = pairwise_rows(dice, [0, 1, 2], (("elo_celo2", "adamw"), ("elo_celo2", "celo2")))
    first = [r for r in rows if r["comparison"] == "elo_celo2 - adamw"]
    assert [r["fold"] for r in first] == [0, 1, 2, "mean", "sd", "ci95_lo", "ci95_hi"]
    assert first[0] == {
        "comparison": "elo_celo2 - adamw",
        "fold": 0,
        "first_test_dice_micro": 0.90,
        "second_test_dice_micro": 0.89,
        "difference": pytest.approx(0.01),
    }
    assert first[3]["difference"] == pytest.approx((0.01 + 0.02 + 0.01) / 3)
    assert first[5]["difference"] < first[3]["difference"] < first[6]["difference"]
    second = [r for r in rows if r["comparison"] == "elo_celo2 - celo2"]
    assert second[3]["difference"] == pytest.approx(0.02) and second[4]["difference"] == pytest.approx(0.0, abs=1e-12)


def _label_positions(values, ylim, height):
    """Where each label ends up, in points from the bottom of the axis."""
    offsets = label_offsets(values, ylim, height)
    low, high = ylim
    return {arm: (v - low) / (high - low) * height + offsets[arm] for arm, v in values.items()}


def test_end_labels_that_do_not_collide_stay_at_their_lines():
    assert label_offsets({"celo2": 0.2, "adamw": 0.8}, (0.0, 1.0), 200.0) == {"celo2": 0.0, "adamw": 0.0}


def test_two_colliding_end_labels_are_spread_evenly_around_their_middle():
    """Lines ending 4 pt apart get labels 12 pt apart: each moves 4 pt away from the other."""
    offsets = label_offsets({"celo2": 0.50, "adamw": 0.52}, (0.0, 1.0), 200.0)
    assert offsets == {"celo2": pytest.approx(-4.0), "adamw": pytest.approx(4.0)}


def test_spreading_one_pair_must_not_push_a_label_into_a_third():
    """The report's own case (2026-11-16): Celo2 and AdamW end together and ELO-Celo2 just above them. Spreading
    the pair alone moved AdamW's label onto ELO-Celo2's."""
    values = {"celo2": 0.8658, "adamw": 0.8662, "elo_celo2": 0.8730}
    at = _label_positions(values, (0.769, 0.885), 195.0)
    assert at["celo2"] < at["adamw"] < at["elo_celo2"]  # the order of the lines is kept
    assert at["adamw"] - at["celo2"] >= 12.0 - 1e-6 and at["elo_celo2"] - at["adamw"] >= 12.0 - 1e-6


def test_a_label_far_from_a_colliding_pair_is_left_alone():
    offsets = label_offsets({"celo2": 0.2, "adamw": 0.80, "elo_celo2": 0.81}, (0.0, 1.0), 200.0)
    assert offsets["celo2"] == 0.0
    assert offsets["adamw"] == pytest.approx(-5.0) and offsets["elo_celo2"] == pytest.approx(5.0)
