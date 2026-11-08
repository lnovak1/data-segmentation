"""Stage rules fixed before training (spec §7.3, §7.5; D10, D12)."""

from unittest.mock import ANY

import pytest

from segstudy.stages import (
    ScreenResult,
    Selection,
    StageError,
    TestLockError,
    check_test_lock,
    half_decade_neighbor,
    select_lr,
)
from segstudy.tracking import RunInfo

GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]


def r(lr: float, dice: float) -> ScreenResult:
    return ScreenResult(lr, dice, f"run{lr}")


def test_half_decade_ladder():
    assert half_decade_neighbor(1e-5, "down") == pytest.approx(3e-6)
    assert half_decade_neighbor(3e-6, "down") == pytest.approx(1e-6)
    assert half_decade_neighbor(1e-3, "up") == pytest.approx(3e-3)
    assert half_decade_neighbor(3e-3, "up") == pytest.approx(1e-2)
    assert half_decade_neighbor(3e-5, "up") == pytest.approx(1e-4)
    with pytest.raises(ValueError, match="ladder"):
        half_decade_neighbor(2e-4, "up")


def test_interior_winner_and_tie_goes_to_smaller():
    assert select_lr([r(lr, d) for lr, d in zip(GRID, [0.1, 0.5, 0.5, 0.2, 0.1], strict=True)], GRID, 2) == Selection(
        3e-5, None, ANY
    )


def test_edge_winner_owes_extensions_then_stops():
    base = [r(lr, d) for lr, d in zip(GRID, [0.9, 0.5, 0.4, 0.3, 0.2], strict=True)]
    s1 = select_lr(base, GRID, 2)
    assert s1.lr is None and s1.owed_extension == pytest.approx(3e-6)
    s2 = select_lr([r(3e-6, 0.95), *base], GRID, 2)
    assert s2.lr is None and s2.owed_extension == pytest.approx(1e-6)
    s3 = select_lr([r(1e-6, 0.96), r(3e-6, 0.95), *base], GRID, 2)
    assert s3.lr == pytest.approx(1e-6) and s3.owed_extension is None and "limit" in s3.note


def test_upper_edge_and_an_extension_that_loses():
    base = [r(lr, d) for lr, d in zip(GRID, [0.1, 0.2, 0.3, 0.4, 0.5], strict=True)]
    assert select_lr(base, GRID, 2).owed_extension == pytest.approx(3e-3)
    s = select_lr([*base, r(3e-3, 0.45)], GRID, 2)  # the extension is worse: 1e-3 is now interior
    assert s.lr == pytest.approx(1e-3) and s.owed_extension is None


def test_no_extensions_allowed_selects_the_edge():
    s = select_lr([r(lr, d) for lr, d in zip(GRID, [0.9, 0.5, 0.4, 0.3, 0.2], strict=True)], GRID, 0)
    assert s.lr == pytest.approx(1e-5) and "limit" in s.note


def test_select_needs_results():
    with pytest.raises(StageError, match="screen"):
        select_lr([], GRID, 2)


FAKE_RUN = RunInfo("t0", "1", "test/adamw", "FINISHED", 0, {}, {}, {})
LOCK_OK = {
    "finished_folds": {0, 1, 2, 3, 4},
    "n_folds": 5,
    "descends_from_protocol": True,
    "dirty": False,
    "existing_tests": [],
    "reason": None,
}


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"finished_folds": {0, 1, 2, 3}}, "fold"),
        ({"descends_from_protocol": False}, "protocol-v1"),
        ({"dirty": True}, "uncommitted"),
        ({"existing_tests": [FAKE_RUN]}, "reason"),
    ],
)
def test_test_lock_refuses(kw, match):
    with pytest.raises(TestLockError, match=match):
        check_test_lock(**{**LOCK_OK, **kw})


def test_first_evaluation_passes_and_reevaluation_with_reason_is_flagged():
    assert check_test_lock(**LOCK_OK) is False
    assert check_test_lock(**{**LOCK_OK, "existing_tests": [FAKE_RUN], "reason": "bug in metric"}) is True


def test_a_diverged_lr_counts_as_tried_with_the_worst_score():  # review C2
    base = [r(lr, d) for lr, d in zip(GRID, [0.1, 0.2, 0.3, 0.5, float("-inf")], strict=True)]
    s = select_lr(base, GRID, 2)  # 1e-3 diverged, so 3e-4 is inside the tried range: no extension owed
    assert s.lr == pytest.approx(3e-4) and s.owed_extension is None
    s2 = select_lr(
        [*[r(lr, d) for lr, d in zip(GRID, [0.1, 0.2, 0.3, 0.4, 0.5], strict=True)], r(3e-3, float("-inf"))], GRID, 2
    )  # the owed extension diverged: 1e-3 is interior now
    assert s2.lr == pytest.approx(1e-3) and s2.owed_extension is None


def test_every_lr_diverging_is_an_error():
    with pytest.raises(StageError, match="diverged"):
        select_lr([r(lr, float("-inf")) for lr in GRID], GRID, 2)


def test_assert_comparable_names_the_differing_key():  # review I8
    from segstudy.stages import assert_comparable

    a = RunInfo("a", "1", "fold1", "FINISHED", 0, {"manifest_sha256": "m1", "seed": "1"}, {}, {})
    b = RunInfo("b", "1", "fold2", "FINISHED", 0, {"manifest_sha256": "m2", "seed": "1"}, {}, {})
    assert_comparable([a, a], ["manifest_sha256", "seed"], "x")
    with pytest.raises(StageError, match="manifest_sha256"):
        assert_comparable([a, b], ["manifest_sha256", "seed"], "the CV")
