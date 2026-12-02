"""The whole study on the tiny COCO, through the real queue and worker (spec §7, §9; Task 18)."""

import configparser
import csv
import json
import shutil
import subprocess

import pytest
from conftest import CFG, TINY_EDITS

from segstudy import jobs
from segstudy.config import machine_paths
from segstudy.data import coco
from segstudy.data.manifest import load_manifest
from segstudy.queue import submit
from segstudy.report import build_report
from segstudy.tracking import Tracker
from segstudy.worker import Worker

pytestmark = pytest.mark.slow
EXPERIMENT = "e2e"


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def study(tiny_coco, tmp_path, monkeypatch):
    monkeypatch.setattr(coco, "ANNOTATIONS_URL", tiny_coco.annotations_url)
    remote, clone = tmp_path / "origin.git", tmp_path / "clone"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "clone", "-q", str(remote), str(clone))
    for k, v in (
        ("user.email", "e2e@example.com"),
        ("user.name", "e2e"),
        ("commit.gpgsign", "false"),
        ("tag.gpgsign", "false"),
    ):
        _git(clone, "config", k, v)
    parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read(CFG, encoding="utf-8")
    edits = {
        **TINY_EDITS,
        "study": {"experiment": EXPERIMENT},
        "data": {"image_size": "64", "pool_size": "48", "feature_min_cosine": "0.9999"},
        "train": {**TINY_EDITS["train"], "max_steps": "2", "eval_every": "2"},
    }
    for section, values in edits.items():
        for key, value in values.items():
            parser.set(section, key, value)
    (clone / "configs").mkdir()
    with (clone / "configs" / "coco_person.cfg").open("w", encoding="utf-8") as f:
        parser.write(f)
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "study config")
    _git(clone, "push", "-q", "origin", "main")

    paths = machine_paths({"SEGSTUDY_HOME": str(tmp_path / "home"), "SEGSTUDY_BACKUP_DIR": str(tmp_path / "backup")})
    paths.mlflow_dir.mkdir(parents=True)
    tracker = Tracker(
        f"sqlite:///{paths.mlflow_dir / 'mlflow.db'}", allow_local=True, artifact_root=paths.mlflow_dir / "artifacts"
    )
    _git(tmp_path, "clone", "-q", str(remote), str(paths.repo_dir))

    def runner(worktree, run_id):
        status = jobs.run_job(run_id, tracker=tracker, paths=paths, repo_root=worktree, device="cpu")
        return 0 if status in ("FINISHED", "KILLED") else 1

    worker = Worker(tracker, paths, experiment=EXPERIMENT, host="e2e", runner=runner, sync_env=False)

    def queue_and_run(stage, **kw):
        ids = submit(tracker, experiment=EXPERIMENT, stage=stage, repo=clone, **kw)
        for job in iter(worker.next_job, None):
            worker.execute(job)
        statuses = {tracker.get(i).status for i in ids}
        errors = [tracker.get(i).tags.get("error") for i in ids if tracker.get(i).status != "FINISHED"]
        assert statuses == {"FINISHED"}, (stage, errors)
        return ids

    return tracker, clone, paths, queue_and_run


def test_the_whole_study_runs_and_reports(study, tmp_path):
    tracker, clone, paths, queue_and_run = study
    (manifest_run,) = queue_and_run("manifest")

    # stage 0: commit the manifest, then freeze the protocol (spec §7.2)
    (clone / "manifests").mkdir()
    shutil.copy(
        tracker.download(manifest_run, "manifest.json", tmp_path / "m"), clone / "manifests" / "coco_person_v1.json"
    )
    manifest, _ = load_manifest(clone / "manifests" / "coco_person_v1.json")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "manifest v1")
    _git(clone, "tag", "-a", "protocol-v1", "-m", "freeze")
    _git(clone, "push", "-q", "origin", "main", "protocol-v1")

    queue_and_run("prepare")
    assert len(queue_and_run("screen")) == 10  # 5 arms × 2 LRs
    assert len(queue_and_run("cv")) == 20  # 5 arms × folds 1–4
    assert len(queue_and_run("test", arm="celo2")) == 1 and len(queue_and_run("test", arm="adamw")) == 1

    # The study as it stood when the primary result was reported: ELO-Celo2 trained but not yet evaluated.
    before = tmp_path / "reports_primary_only"
    assert set(build_report(tracker, EXPERIMENT, before)) == {"celo2", "adamw"}
    assert not (before / "added_arms.csv").exists()
    primary_only = (before / "primary.csv").read_text()

    assert len(queue_and_run("test", arm="elo_celo2")) == 1
    out = tmp_path / "reports"
    sources = build_report(tracker, EXPERIMENT, out)
    assert set(sources) == {"celo2", "adamw", "elo_celo2"}
    assert (out / "primary.csv").read_text() == primary_only  # the added arm never changes the primary table
    with (out / "added_arms.csv").open() as f:
        added = list(csv.DictReader(f))
    assert [r["comparison"] for r in added[::9]] == ["elo_celo2 - adamw", "elo_celo2 - celo2"] and len(added) == 18
    elo_children = {c.name: c for c in tracker.children(sources["elo_celo2"]["test_run"])}
    assert [float(r["first_test_dice_micro"]) for r in added[:5]] == [
        pytest.approx(elo_children[f"fold{k}"].metrics["test/dice_micro"]) for k in range(5)
    ]
    with (out / "bootstrap.csv").open() as f:
        assert [r["comparison"].split(",")[0] for r in csv.DictReader(f)] == [
            "celo2_ensemble - adamw_ensemble",
            "elo_celo2_ensemble - adamw_ensemble",
            "elo_celo2_ensemble - celo2_ensemble",
        ]
    with (out / "per_fold.csv").open() as f:
        assert [r["arm"] for r in csv.DictReader(f)][::6] == ["celo2", "adamw", "elo_celo2"]

    # The fourth arm (D43): its test evaluation adds rows and changes none that existed.
    tables = (
        "primary.csv",
        "per_fold.csv",
        "metrics_summary.csv",
        "bootstrap.csv",
        "cv_validation.csv",
        "added_arms.csv",
    )
    three_arms = {name: (out / name).read_text().splitlines() for name in tables}
    assert len(queue_and_run("test", arm="quant_elo_celo2")) == 1
    out4 = tmp_path / "reports_four_arms"
    assert list(build_report(tracker, EXPERIMENT, out4)) == ["celo2", "adamw", "elo_celo2", "quant_elo_celo2"]
    four_arms = {name: (out4 / name).read_text().splitlines() for name in tables}
    assert four_arms["primary.csv"] == three_arms["primary.csv"]
    for name in tables:
        assert four_arms[name][: len(three_arms[name])] == three_arms[name], name
    with (out4 / "added_arms.csv").open() as f:
        added4 = list(csv.DictReader(f))
    assert [r["comparison"] for r in added4[::9]] == [
        "elo_celo2 - adamw",
        "elo_celo2 - celo2",
        "quant_elo_celo2 - elo_celo2",
        "quant_elo_celo2 - adamw",
    ]
    assert [float(r["second_test_dice_micro"]) for r in added4[18:23]] == [
        pytest.approx(elo_children[f"fold{k}"].metrics["test/dice_micro"]) for k in range(5)
    ]
    with (out4 / "bootstrap.csv").open() as f:
        assert [r["comparison"].split(",")[0] for r in csv.DictReader(f)][3:] == [
            "quant_elo_celo2_ensemble - elo_celo2_ensemble",
            "quant_elo_celo2_ensemble - adamw_ensemble",
        ]
    assert (out4 / "curves.png").exists() and (out4 / "curves.pdf").exists()

    # The fifth arm (D54): its test evaluation adds rows and changes none that existed.
    assert len(queue_and_run("test", arm="quant_amp_elo_celo2")) == 1
    out5 = tmp_path / "reports_five_arms"
    sources5 = build_report(tracker, EXPERIMENT, out5)
    assert list(sources5) == ["celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2"]
    five_arms = {name: (out5 / name).read_text().splitlines() for name in tables}
    assert five_arms["primary.csv"] == four_arms["primary.csv"]
    for name in tables:
        assert five_arms[name][: len(four_arms[name])] == four_arms[name], name
    with (out5 / "added_arms.csv").open() as f:
        added5 = list(csv.DictReader(f))
    assert [r["comparison"] for r in added5[::9]] == [
        "elo_celo2 - adamw",
        "elo_celo2 - celo2",
        "quant_elo_celo2 - elo_celo2",
        "quant_elo_celo2 - adamw",
        "quant_amp_elo_celo2 - elo_celo2",  # the planned comparison (D55)
        "quant_amp_elo_celo2 - quant_elo_celo2",
        "quant_amp_elo_celo2 - adamw",
    ]
    assert [float(r["second_test_dice_micro"]) for r in added5[36:41]] == [
        pytest.approx(elo_children[f"fold{k}"].metrics["test/dice_micro"]) for k in range(5)
    ]
    with (out5 / "bootstrap.csv").open() as f:
        assert [r["comparison"].split(",")[0] for r in csv.DictReader(f)][5:] == [
            "quant_amp_elo_celo2_ensemble - elo_celo2_ensemble",
            "quant_amp_elo_celo2_ensemble - quant_elo_celo2_ensemble",
            "quant_amp_elo_celo2_ensemble - adamw_ensemble",
        ]

    # The pairing by fold (D22, D54): in fold k the fifth arm starts from the same weights and sees the same
    # batches as every other arm, so the loss and the gradient norm of its first step, which are computed before
    # any update, equal theirs to the last bit.
    def first_step(arm, fold):
        test_children = {c.name: c for c in tracker.children(sources5[arm]["test_run"])}
        run = test_children[f"fold{fold}"].tags["source_run_id"]
        return [tracker.metric_history(run, key)[0].value for key in ("train/loss", "train/grad_norm")]

    for fold in range(5):
        assert first_step("quant_amp_elo_celo2", fold) == first_step("elo_celo2", fold), fold
        assert first_step("quant_amp_elo_celo2", fold) == first_step("adamw", fold), fold
    for name in (
        "primary.csv",
        "per_fold.csv",
        "metrics_summary.csv",
        "bootstrap.csv",
        "cv_validation.csv",
        "curves.pdf",
        "curves.png",
        "sources.json",
    ):
        assert (out / name).exists(), name
    with (out / "primary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["fold"] for r in rows] == ["0", "1", "2", "3", "4", "mean", "sd", "ci95_lo", "ci95_hi"]
    folds = rows[:5]
    for r in folds:
        assert float(r["difference"]) == pytest.approx(
            float(r["celo2_test_dice_micro"]) - float(r["adamw_test_dice_micro"])
        )
    assert float(rows[5]["difference"]) == pytest.approx(sum(float(r["difference"]) for r in folds) / 5)
    for arm in ("celo2", "adamw"):
        children = {c.name: c for c in tracker.children(sources[arm]["test_run"])}
        assert [float(r[f"{arm}_test_dice_micro"]) for r in folds] == [
            pytest.approx(children[f"fold{k}"].metrics["test/dice_micro"]) for k in range(5)
        ]
    assert json.loads((out / "sources.json").read_text()) == sources
    for arm in ("celo2", "adamw"):
        assert set(sources[arm]["children"]) == {"fold0", "fold1", "fold2", "fold3", "fold4", "ensemble"}
        test_children = tracker.children(sources[arm]["test_run"])
        assert all(c.tags["test_ids_sha256"] == test_children[0].tags["test_ids_sha256"] for c in test_children)
    with (out / "cv_validation.csv").open() as f:
        cv = list(csv.DictReader(f))
    assert [r["fold0_lr_chosen_here"] for r in cv if r["arm"] == "adamw"] == [
        "true",
        "false",
        "false",
        "false",
        "false",
    ]
    assert (paths.backup_dir / "mlflow.db").exists()  # the worker backed up after every job
    assert len(tracker.get(sources["adamw"]["test_run"]).tags["test_ids_sha256"]) == 64 and manifest.test
