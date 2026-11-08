"""The ``segstudy`` command line: thin wrappers, loud errors (spec §9.3)."""

import pytest

from segstudy import cli


def test_tracker_commands_need_the_tracking_uri(monkeypatch, capsys):
    monkeypatch.delenv("SEGSTUDY_TRACKING_URI", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["run-job", "abc"])
    assert exit_info.value.code == 2 and "SEGSTUDY_TRACKING_URI" in capsys.readouterr().err


def test_fetch_manifest_writes_and_refuses_to_overwrite(monkeypatch, tracker, experiment, tmp_path, capsys):
    rid = tracker.create_run(experiment, "manifest/v1")
    (tmp_path / "manifest.json").write_text('{"version": 1}\n')
    (tmp_path / "audit.json").write_text("{}\n")
    (tmp_path / "audit.html").write_text("<html></html>\n")
    for name in ("manifest.json", "audit.json", "audit.html"):
        tracker.log_artifact(rid, tmp_path / name)
    monkeypatch.setattr(cli, "_tracker", lambda: tracker)
    monkeypatch.setenv("SEGSTUDY_HOME", str(tmp_path / "home"))
    out = tmp_path / "repo" / "manifests" / "coco_person_v1.json"
    cli.main(["fetch-manifest", rid, "--out", str(out)])
    assert out.read_text() == '{"version": 1}\n' and "audit.html" in capsys.readouterr().out
    cli.main(["fetch-manifest", rid, "--out", str(out)])  # same content: fine
    out.write_text('{"version": 2}\n')
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch-manifest", rid, "--out", str(out)])
    assert exit_info.value.code == 1 and "overwrite" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv", [["worker"], ["status"], ["cancel", "x"], ["resume", "x"], ["fetch-manifest", "x"], ["report"]]
)
def test_every_tracker_command_needs_the_tracking_uri(argv, monkeypatch, capsys):
    monkeypatch.delenv("SEGSTUDY_TRACKING_URI", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2 and "SEGSTUDY_TRACKING_URI" in capsys.readouterr().err
