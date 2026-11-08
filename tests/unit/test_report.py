"""The paired report only pairs runs that saw the same data (review I8)."""

import pytest

from segstudy.report import check_paired_folds
from segstudy.stages import StageError


def test_report_refuses_arms_that_saw_different_validation_images(tracker, experiment):
    runs = {}
    for arm, val in (("celo2", "v-a"), ("adamw", "v-b")):
        rid = tracker.create_run(
            experiment,
            f"{arm}-fold0",
            tags={"manifest_sha256": "m", "train_ids_sha256": "t", "val_ids_sha256": val, "seed": "0"},
        )
        runs[arm] = {0: rid}
    with pytest.raises(StageError, match="val_ids_sha256"):
        check_paired_folds(tracker, runs)
    tracker.set_tags(runs["adamw"][0], {"val_ids_sha256": "v-a"})
    check_paired_folds(tracker, runs)
