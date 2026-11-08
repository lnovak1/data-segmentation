"""The MLflow wrapper (spec §8)."""

import http.server
import socket
import threading
from pathlib import Path

import pytest

from segstudy.tracking import MetricRow, Tracker, TrackingError, flatten_config


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, *args):
        pass


def start_health_server(port: int) -> http.server.ThreadingHTTPServer:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_scheduled_run_lifecycle(tracker, experiment):
    rid = tracker.create_run(experiment, "screen/adamw/lr0.0001", tags={"job.stage": "screen"}, scheduled=True)
    run = tracker.get(rid)
    assert run.status == "SCHEDULED" and run.tags["job.stage"] == "screen" and run.name == "screen/adamw/lr0.0001"
    assert [r.run_id for r in tracker.search(experiment, "attributes.status = 'SCHEDULED'")] == [rid]
    tracker.set_status(rid, "RUNNING")
    assert tracker.get(rid).status == "RUNNING"
    tracker.set_status(rid, "FINISHED")
    assert tracker.get(rid).status == "FINISHED" and tracker.search(experiment, "attributes.status = 'SCHEDULED'") == []


def test_rows_last_step_and_children(tracker, experiment):
    parent = tracker.create_run(experiment, "cv/celo2")
    child = tracker.create_run(experiment, "fold1", parent_id=parent)
    assert tracker.last_step(child, "train/loss") == -1
    tracker.log_rows(child, [MetricRow("train/loss", 1.0 / s, s) for s in range(1, 1501)])
    assert tracker.last_step(child, "train/loss") == 1500
    hist = tracker.metric_history(child, "train/loss")
    assert [r.step for r in hist] == list(range(1, 1501)) and hist[0].value == 1.0
    assert [r.run_id for r in tracker.children(parent)] == [child]
    assert tracker.get(child).metrics["train/loss"] == pytest.approx(1 / 1500)


def test_params_tags_and_artifacts(tracker, experiment, tmp_path):
    rid = tracker.create_run(experiment, "r")
    tracker.log_params(rid, {f"section.key{i}": str(i) for i in range(150)})
    tracker.set_tags(rid, {"stage": "cv", "fold": 3})
    run = tracker.get(rid)
    assert len(run.params) == 150 and run.tags["fold"] == "3"
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a.txt").write_text("A")
    (tmp_path / "b.txt").write_text("B")
    tracker.log_artifact(rid, tmp_path / "d", "checkpoint_best")
    tracker.log_artifact(rid, tmp_path / "b.txt")
    got = tracker.download(rid, "checkpoint_best", tmp_path / "out")
    assert (got / "a.txt").read_text() == "A"
    assert tracker.download(rid, "b.txt", tmp_path / "out2").read_text() == "B"


def test_experiment_is_created_once(tracker, experiment):
    assert tracker.experiment_id(experiment) == tracker.experiment_id(experiment)


def test_local_uri_refused_without_flag():
    with pytest.raises(TrackingError, match="local"):
        Tracker("sqlite:///x.db")


def test_require_server_waits_for_late_server():  # Review Focus 3
    port = free_port()
    servers = []
    timer = threading.Timer(1.5, lambda: servers.append(start_health_server(port)))
    timer.start()
    try:
        Tracker(f"http://127.0.0.1:{port}").require_server(wait_seconds=10, interval=0.5)
    finally:
        timer.join()
        for s in servers:
            s.shutdown()


def test_require_server_times_out():
    with pytest.raises(TrackingError, match="unreachable"):
        Tracker(f"http://127.0.0.1:{free_port()}").require_server(wait_seconds=1, interval=0.2)


def test_flatten_config():
    flat = flatten_config({"train": {"max_steps": 12500, "lrs": [1e-5, 1e-4]}, "study": {"manifest": Path("/m.json")}})
    assert flat == {"train.max_steps": "12500", "train.lrs": "1e-05, 0.0001", "study.manifest": "/m.json"}
