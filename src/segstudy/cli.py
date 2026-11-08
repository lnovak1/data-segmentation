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
from segstudy.config import load_config, machine_paths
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
    theta = weights.fetch_theta(cfg["optim.celo2"]["theta_sha256"], paths.weights_dir / "celo2")
    print(f"encoder: {encoder}")
    print(f"celo2 theta: {theta}")


def _run_job(args: argparse.Namespace) -> None:
    from segstudy import jobs  # imported here: it loads JAX, which the other commands do not need

    tracker = _tracker()
    status = jobs.run_job(
        args.run_id, tracker=tracker, paths=machine_paths(), repo_root=args.repo.resolve(), device=args.device
    )
    print(status)
    sys.exit(0 if status in ("FINISHED", "KILLED") else 1)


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
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
