"""``segstudy``: the study's one command line (spec §9.3).

Each subcommand is a thin wrapper around a library function, so every behaviour is tested without the CLI.
Machine paths come from the environment (:func:`config.machine_paths`); commands that talk to MLflow need
``SEGSTUDY_TRACKING_URI`` and wait for the server to answer.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from segstudy import weights
from segstudy.config import ARMS, load_config, machine_paths
from segstudy.tracking import Tracker


def _tracker() -> Tracker:
    uri = machine_paths().tracking_uri
    if not uri:
        print(
            "SEGSTUDY_TRACKING_URI is not set: point it at the MLflow server, e.g. http://<training-pc>:5000",
            file=sys.stderr,
        )
        sys.exit(2)
    tracker = Tracker(uri)
    tracker.require_server()
    return tracker


def _fetch_weights(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    paths = machine_paths()
    m = cfg["model"]
    encoder = weights.fetch_encoder(
        m["encoder_repo"], m["encoder_revision"], m["encoder_sha256"], paths.weights_dir / "encoder"
    )
    print(f"encoder: {encoder}")
    for arm in ARMS:
        theta = weights.fetch_arm_theta(arm, cfg[f"optim.{arm}"].get("theta_sha256"), paths.weights_dir)
        if theta is not None:
            print(f"{arm} theta: {theta}")


def _run_job(args: argparse.Namespace) -> None:
    from segstudy import jobs  # imported here: it loads JAX, which the other commands do not need

    tracker = _tracker()
    status = jobs.run_job(
        args.run_id, tracker=tracker, paths=machine_paths(), repo_root=args.repo.resolve(), device=args.device
    )
    print(status)
    sys.exit(0 if status in ("FINISHED", "KILLED", "SCHEDULED") else 1)


def _fetch_manifest(args: argparse.Namespace) -> None:
    tracker = _tracker()
    dest = machine_paths().home / "audit" / args.run_id
    files = {name: tracker.download(args.run_id, name, dest) for name in ("manifest.json", "audit.json", "audit.html")}
    out: Path = args.out
    if out.exists() and out.read_bytes() != files["manifest.json"].read_bytes():
        print(
            f"{out} exists with other content; refusing to overwrite it (a new manifest is a new version file)",
            file=sys.stderr,
        )
        sys.exit(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(files["manifest.json"], out)
    print(f"manifest: {out}")
    print(f"audit summary: {files['audit.json']}")
    print(f"audit page (contains COCO images; do not commit): {files['audit.html']}")


def _experiment(repo: Path, config: str) -> str:
    return load_config(repo / config)["study"]["experiment"]


def _submit(args: argparse.Namespace) -> None:
    from segstudy.queue import submit

    tracker = _tracker()
    repo = args.repo.resolve()
    ids = submit(
        tracker,
        experiment=_experiment(repo, args.config),
        stage=args.stage,
        repo=repo,
        config=args.config,
        arm=args.arm,
        extend=args.extend,
        reason=args.reason,
    )
    print("\n".join(f"queued {i}" for i in ids) if ids else "nothing new to queue")


def _status(args: argparse.Namespace) -> None:
    from segstudy.queue import status

    rows = status(_tracker(), _experiment(args.repo.resolve(), args.config), limit=args.limit)
    for r in rows:
        line = f"{r['status']:<9} {r['name']:<22} {r['run_id']}  heartbeat {r['heartbeat'] or '-'}"
        if r["error"]:
            line += f"  error: {r['error'][:80]}"
        if r["backup_error"]:
            line += f"  backup: {r['backup_error'][:60]}"
        print(line)


def _cancel(args: argparse.Namespace) -> None:
    from segstudy.queue import cancel

    cancel(_tracker(), args.run_id)
    print(f"cancel requested for {args.run_id}")


def _resume(args: argparse.Namespace) -> None:
    from segstudy.queue import resume

    resume(_tracker(), args.run_id)
    print(f"{args.run_id} queued again")


def _report(args: argparse.Namespace) -> None:
    from segstudy.report import build_report

    sources = build_report(_tracker(), _experiment(args.repo.resolve(), args.config), args.out)
    print(f"report written to {args.out} from {sum(len(s['children']) for s in sources.values())} test runs")


def _worker(args: argparse.Namespace) -> None:
    import signal
    import threading

    from segstudy.worker import Worker

    tracker = _tracker()
    worker = Worker(tracker, machine_paths(), experiment=args.experiment, poll_seconds=args.poll)
    stop = threading.Event()

    def on_term(*_: object) -> None:
        stop.set()
        worker.stop_child()  # the running job checkpoints and ends KILLED; it is resumed on the next start

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    worker.serve_forever(stop)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="segstudy", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fw = sub.add_parser("fetch-weights", help="download the pinned encoder and Celo2 weights and check their hashes")
    fw.add_argument("--config", type=Path, default=Path("configs/coco_person.cfg"))
    fw.set_defaults(func=_fetch_weights)

    rj = sub.add_parser("run-job", help="run one queued job (the worker calls this in the job's worktree)")
    rj.add_argument("run_id")
    rj.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    rj.add_argument("--repo", type=Path, default=Path.cwd(), help="the checkout of the job's commit")
    rj.set_defaults(func=_run_job)

    fm = sub.add_parser("fetch-manifest", help="download a manifest job's manifest (and its audit) for committing")
    fm.add_argument("run_id")
    fm.add_argument("--out", type=Path, default=Path("manifests/coco_person_v1.json"))
    fm.set_defaults(func=_fetch_manifest)
    sm = sub.add_parser("submit", help="queue the jobs of a stage on the training server")
    sm.add_argument("stage", choices=("manifest", "prepare", "bench", "screen", "cv", "test"))
    sm.add_argument("--arm", choices=ARMS)
    sm.add_argument("--extend", choices=ARMS, help="screen only: queue the extension this arm owes")
    sm.add_argument("--reason", help="test only: why a CV that was already evaluated is evaluated again")
    sm.add_argument("--config", default="configs/coco_person.cfg")
    sm.add_argument("--repo", type=Path, default=Path.cwd())
    sm.set_defaults(func=_submit)

    st = sub.add_parser("status", help="the newest jobs, with heartbeat and errors")
    st.add_argument("--limit", type=int, default=30)
    st.add_argument("--config", default="configs/coco_person.cfg")
    st.add_argument("--repo", type=Path, default=Path.cwd())
    st.set_defaults(func=_status)

    rp = sub.add_parser("report", help="build the article's tables and figures from MLflow")
    rp.add_argument("--out", type=Path, default=Path("reports/coco_person"))
    rp.add_argument("--config", default="configs/coco_person.cfg")
    rp.add_argument("--repo", type=Path, default=Path.cwd())
    rp.set_defaults(func=_report)

    wk = sub.add_parser("worker", help="run queued jobs one at a time (the training server starts this)")
    wk.add_argument("--experiment", default="coco-person")
    wk.add_argument("--poll", type=float, default=30.0, help="seconds between queue checks")
    wk.set_defaults(func=_worker)

    for name, func, text in (
        ("cancel", _cancel, "stop a job (a running one checkpoints first)"),
        ("resume", _resume, "queue a KILLED or FAILED job again"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("run_id")
        p.set_defaults(func=func)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
