"""The summary of the evaluations of a meta-training run (metatrain/eval_summary.py): means over the last
steps and over the seeds, and a run with a non-finite loss is refused."""

import json

import pytest

from metatrain.eval_summary import summarise, summarise_run


def write_run(path, losses, tests):
    """A metrics file as eval_checkpoint.sh writes it: one JSON object per step, some with a test evaluation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"step": i, "train loss": loss} | tests.get(i, {}) for i, loss in enumerate(losses)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_one_run_takes_the_last_100_steps_and_the_last_test_evaluation(tmp_path):
    losses = [5.0] * 50 + [1.0] * 100  # the first 50 steps must not enter the last-100 mean
    tests = {0: {"test loss": 9.0, "test accuracy": 0.1}, 149: {"test loss": 0.5, "test accuracy": 0.8}}
    write_run(tmp_path / "run.jsonl", losses, tests)
    assert summarise_run(tmp_path / "run.jsonl") == {
        "steps": 150,
        "train_loss_last100": 1.0,
        "train_loss_mean": pytest.approx((50 * 5.0 + 100 * 1.0) / 150),
        "test_loss": 0.5,
        "test_accuracy": 0.8,
    }


def test_runs_are_averaged_over_seeds_then_over_tasks(tmp_path):
    end = {0: {"test loss": 1.0, "test accuracy": 0.5}}
    write_run(tmp_path / "averaged" / "mlp_mnist-8x8x1_seed0.jsonl", [1.0], end)
    write_run(tmp_path / "averaged" / "mlp_mnist-8x8x1_seed1.jsonl", [3.0], end)
    write_run(tmp_path / "averaged" / "mlp_svhn-8x8x3_seed0.jsonl", [4.0], end)
    write_run(tmp_path / "last" / "mlp_mnist-8x8x1_seed0.jsonl", [7.0], end)
    (tmp_path / "empty").mkdir()  # a folder without runs is left out

    summary = summarise(tmp_path)

    assert set(summary) == {"averaged", "last"}
    averaged = summary["averaged"]
    assert averaged["mlp_mnist-8x8x1"]["train_loss_last100"] == 2.0
    assert averaged["mlp_mnist-8x8x1"]["seeds"] == 2
    assert averaged["mlp_svhn-8x8x3"]["seeds"] == 1
    assert averaged["mean of tasks"]["train_loss_last100"] == 3.0  # (2.0 + 4.0) / 2: tasks weigh the same
    assert summary["last"]["mean of tasks"]["train_loss_last100"] == 7.0


def test_a_run_with_a_non_finite_loss_is_refused(tmp_path):
    path = tmp_path / "run.jsonl"
    first = '{"step": 0, "train loss": 1.0, "test loss": 1.0, "test accuracy": 0.5}'
    path.write_text(first + '\n{"step": 1, "train loss": NaN}\n')
    with pytest.raises(ValueError, match="not finite"):
        summarise_run(path)
