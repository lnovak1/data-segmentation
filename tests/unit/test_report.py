"""The paired report only pairs runs that saw the same data (review I8), and adds ELO-Celo2 without touching
the primary Celo2 − AdamW comparison (D39)."""

import pytest

from segstudy.report import ADDED, COMPARISONS, PRIMARY, check_paired_folds, label_offsets, pairwise_rows, report_arms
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
    assert PRIMARY == ("celo2", "adamw") and ADDED == ("elo_celo2",)
    assert COMPARISONS == (("elo_celo2", "adamw"), ("elo_celo2", "celo2"))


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


def test_end_labels_closer_than_five_percent_of_the_axis_are_spread_out():
    """Offsets are in points; the two-arm figure of the primary report keeps its ∓6 dodge."""
    assert label_offsets({"celo2": 0.860, "adamw": 0.862}, (0.0, 1.0)) == {"celo2": -6.0, "adamw": 6.0}
    assert label_offsets({"celo2": 0.2, "adamw": 0.8}, (0.0, 1.0)) == {"celo2": 0.0, "adamw": 0.0}
    close = label_offsets({"celo2": 0.860, "adamw": 0.864, "elo_celo2": 0.862}, (0.0, 1.0))
    assert close == {"celo2": -12.0, "elo_celo2": 0.0, "adamw": 12.0}
    mixed = label_offsets({"celo2": 0.2, "adamw": 0.80, "elo_celo2": 0.81}, (0.0, 1.0))
    assert mixed == {"celo2": 0.0, "adamw": -6.0, "elo_celo2": 6.0}
