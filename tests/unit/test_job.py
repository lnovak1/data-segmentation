"""A queued job is an MLflow run with ``job.*`` tags (spec §9.3)."""

import pytest

from segstudy.queue import STAGES, Job, JobError
from segstudy.tracking import RunInfo

TAGS = {
    "job.stage": "screen",
    "job.arm": "celo2",
    "job.lr": "0.0001",
    "job.fold": "0",
    "job.commit": "a" * 40,
    "job.config": "configs/coco_person.cfg",
}


def run(**tags):
    return RunInfo("rid", "1", "lr0.0001", "SCHEDULED", 0, {**TAGS, **tags}, {}, {})


def test_from_run_reads_the_job_tags():
    job = Job.from_run(run())
    assert job == Job("rid", "screen", "celo2", 1e-4, 0, "a" * 40, "configs/coco_person.cfg")
    assert STAGES == ("manifest", "prepare", "bench", "screen", "cv", "test")


def test_standalone_stages_need_no_arm_lr_or_fold():
    job = Job.from_run(run(**{"job.stage": "manifest", "job.arm": "", "job.lr": "", "job.fold": ""}))
    assert (job.arm, job.lr, job.fold) == (None, None, None)


@pytest.mark.parametrize(
    "tags, match",
    [
        ({"job.stage": "train"}, "stage"),
        ({"job.arm": "muon"}, "arm"),
        ({"job.lr": ""}, "lr"),
        ({"job.fold": "-1"}, "fold"),
        ({"job.commit": ""}, "commit"),
    ],
)
def test_invalid_jobs_are_refused(tags, match):
    with pytest.raises(JobError, match=match):
        Job.from_run(run(**tags))


def test_missing_tag_is_refused():
    info = run()
    del info.tags["job.config"]
    with pytest.raises(JobError, match=r"job\.config"):
        Job.from_run(info)
