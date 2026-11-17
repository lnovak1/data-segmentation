"""One fold run: an arm, a learning rate and a fold, trained for a fixed number of steps (spec §7.1, §8).

**What a run does.** Train the ResNet18-UNet on the fold's train ids for ``max_steps`` optimizer steps
(D11). Every ``eval_every`` steps, evaluate the whole validation fold; the best of those checkpoints by
validation micro Dice (ties keep the earlier) is the run's model. The seed is the fold index, the same for
every arm, so a fold is a paired comparison (D22).

**Separation** (spec §5.5). The train ids and the validation ids come from the manifest and must be
disjoint (:func:`assert_disjoint`); the loader is built from the train ids only; evaluation runs BatchNorm
in inference mode and never writes its statistics. The SHA-256 of both id lists is logged.

**Exactly-once metrics across resumes.** Metric rows are kept in memory. At each validation the run
writes ``checkpoint_best/`` (if improved), then ``checkpoint_last/`` *including the rows not yet sent*, and
only then sends the rows to MLflow. A resumed run reloads ``checkpoint_last/``, sends again only the rows
MLflow does not already hold (by step), and continues from the checkpoint's step. Because every batch is
keyed by (seed, fold, epoch, index), the resumed run sees exactly the data it would have seen (D23). A stop
request checkpoints at the current step. Checkpoint files are written whole: a temporary file, fsync, rename,
fsync of the folder — a crash leaves the previous checkpoint, never half of a new one.

**Refusals.** No GPU visible (unless ``device="cpu"``); a resume whose config identity, manifest or fold
differs from what the run recorded; a non-finite loss (``checkpoint_last/`` from the last validation stays).
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import platform
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from segstudy.config import MachinePaths, config_sha256
from segstudy.data.cache import Cache
from segstudy.data.loader import TrainLoader, iter_eval
from segstudy.data.manifest import Manifest
from segstudy.hashing import ids_sha256
from segstudy.losses import dice_bce
from segstudy.metrics import pixel_counts, pixel_scores, summarize_pixels
from segstudy.model import UNetResNet18, pretrained_variables
from segstudy.optim import build_optimizer, make_schedule, state_nbytes
from segstudy.queue import Job
from segstudy.tracking import MetricRow, Tracker, flatten_config
from segstudy.weights import fetch_arm_theta, fetch_encoder

PER_IMAGE_COLUMNS = ["image_id", "tp", "fp", "fn", "tn", "dice", "iou", "precision", "recall", "loss"]
PACKAGES = ("jax", "jaxlib", "jax-cuda13-plugin", "flax", "optax", "dm-haiku", "celo2-optax", "mlflow", "numpy")


class TrainError(Exception):
    """The run cannot start or continue; the message says why and what to do."""


class Diverged(TrainError):  # noqa: N818 (an outcome of the run, recorded as such)
    """The loss became non-finite: the run ends, and the screen counts its LR as tried with the worst score."""


class Stopped(Exception):  # noqa: N818 (a stop request, not an error)
    """A stop request was honoured; ``checkpoint_last/`` holds the current step."""


class StopFlag(Protocol):
    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class FoldResult:
    best_step: int
    best_val_dice: float
    steps: int


@dataclass(frozen=True)
class EvalResult:
    ids: list[str]
    counts: np.ndarray  # N×4 [tp, fp, fn, tn]
    losses: np.ndarray  # N
    probs_u8: np.ndarray | None  # N×S×S, sigmoid probability × 255


# ------------------------------------------------------------------------------------------- checkpoints


def _fsync_dir(folder: Path) -> None:
    with contextlib.suppress(OSError):  # not every filesystem lets a folder be opened
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_whole(path: Path, blob: bytes) -> None:
    """Write ``blob`` to ``path`` so that a crash leaves either the old file or the new one, never a mix."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def save_checkpoint(
    path: Path,
    variables: dict,
    opt_state: Any,
    step: int,
    pending: Sequence[MetricRow],
    meta: Mapping[str, Any] | None = None,
) -> None:
    """Write ``path/state.msgpack``: the leaves of variables and optimizer state, the step, the metric rows
    not yet sent, and ``meta``. Leaves are restored against a fresh template (:func:`load_checkpoint`)
    because Celo2's optimizer state is a custom pytree."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree.leaves({"variables": variables, "opt_state": opt_state})
    blob = serialization.msgpack_serialize(
        {
            "step": step,
            "leaves": {str(i): np.asarray(x) for i, x in enumerate(leaves)},
            "pending": [[r.key, float(r.value), int(r.step)] for r in pending],
            "meta": json.dumps(dict(meta or {})),
        }
    )
    _write_whole(path / "state.msgpack", blob)


def load_checkpoint(path: Path, template: dict) -> dict:
    """``{"variables", "opt_state", "step", "pending", "meta"}`` restored into ``template``'s structure."""
    saved = serialization.msgpack_restore((Path(path) / "state.msgpack").read_bytes())
    ref, treedef = jax.tree.flatten({"variables": template["variables"], "opt_state": template["opt_state"]})
    if len(saved["leaves"]) != len(ref):
        raise TrainError(f"{path}: {len(saved['leaves'])} tensors saved, the model and optimizer have {len(ref)}")
    leaves = []
    for i, r in enumerate(ref):
        arr = np.asarray(saved["leaves"][str(i)])
        if arr.shape != np.shape(r):
            raise TrainError(f"{path}: tensor {i} has shape {arr.shape}, expected {np.shape(r)}")
        leaves.append(jnp.asarray(arr, dtype=jnp.asarray(r).dtype))
    restored = jax.tree.unflatten(treedef, leaves)
    pending = [MetricRow(str(k), float(v), int(s)) for k, v, s in saved.get("pending", [])]
    return {**restored, "step": int(saved["step"]), "pending": pending, "meta": json.loads(saved.get("meta", "{}"))}


# ------------------------------------------------------------------------------------------- steps


def make_train_step(cfg: dict, tx: optax.GradientTransformation) -> Callable:
    """Jitted ``(state, images, labels) → (state, loss, grad_norm, update_norm)``; BatchNorm in training mode."""
    model = UNetResNet18()
    bce_w, dice_w = cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"]

    def loss_fn(params, batch_stats, images, labels):
        logits, updates = model.apply(
            {"params": params, "batch_stats": batch_stats}, images, True, mutable=["batch_stats"]
        )
        return dice_bce(logits, labels, bce_w, dice_w), updates["batch_stats"]

    @partial(jax.jit, donate_argnums=0)
    def train_step(state, images, labels):
        (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state["params"], state["batch_stats"], images, labels
        )
        updates, opt_state = tx.update(grads, state["opt_state"], state["params"])
        new = {
            "params": optax.apply_updates(state["params"], updates),
            "batch_stats": batch_stats,
            "opt_state": opt_state,
        }
        return new, loss, optax.tree.norm(grads), optax.tree.norm(updates)

    return train_step


def make_eval_step(cfg: dict) -> Callable:
    """Jitted ``(variables, images, labels) → (probs_u8, counts, per-image losses)``; BatchNorm in inference
    mode, nothing written back (spec §5.5, row 5)."""
    model = UNetResNet18()
    bce_w, dice_w = cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"]
    threshold = cfg["train"]["threshold"]

    @jax.jit
    def eval_step(variables, images, labels):
        logits = cast(jax.Array, model.apply(variables, images, False))
        probs_u8 = jnp.round(jax.nn.sigmoid(logits[..., 0]) * 255.0).astype(jnp.uint8)
        losses = jax.vmap(lambda lg, lb: dice_bce(lg[None], lb[None], bce_w, dice_w))(logits, labels)
        return probs_u8, pixel_counts(logits, labels, threshold), losses

    return eval_step


def evaluate(
    eval_step: Callable,
    variables: dict,
    cache: Cache,
    split: str,
    ids: Sequence[str],
    batch_size: int,
    keep_probs: bool = False,
) -> EvalResult:
    """Run ``eval_step`` over ``ids`` of ``split``; counts and losses per image, probability maps if asked."""
    counts, losses, probs = [], [], []
    for _, images, labels, real in iter_eval(cache, split, ids, batch_size):
        p, c, lv = eval_step(variables, jnp.asarray(images), jnp.asarray(labels))
        counts.append(np.asarray(c)[:real])
        losses.append(np.asarray(lv)[:real])
        if keep_probs:
            probs.append(np.asarray(p)[:real])
    return EvalResult(
        list(ids), np.concatenate(counts), np.concatenate(losses), np.concatenate(probs) if keep_probs else None
    )


def val_rows(result: EvalResult, step: int, prefix: str = "val") -> list[MetricRow]:
    """``<prefix>/loss`` and ``<prefix>/{dice,iou,precision,recall}_{micro,mean}`` at ``step``."""
    pix = summarize_pixels(result.counts)
    rows = [MetricRow(f"{prefix}/loss", float(np.mean(result.losses)), step)]
    rows += [
        MetricRow(f"{prefix}/{k}_{agg}", float(pix[agg][k]), step)
        for agg in ("micro", "mean")
        for k in ("dice", "iou", "precision", "recall")
    ]
    return rows


def write_per_image(path: Path, result: EvalResult) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, PER_IMAGE_COLUMNS)
        w.writeheader()
        for image_id, c, loss in zip(result.ids, result.counts, result.losses, strict=True):
            w.writerow(
                {
                    "image_id": image_id,
                    "tp": int(c[0]),
                    "fp": int(c[1]),
                    "fn": int(c[2]),
                    "tn": int(c[3]),
                    **pixel_scores(*c[:3]),
                    "loss": float(loss),
                }
            )


# ------------------------------------------------------------------------------------------- the run


def assert_disjoint(train_ids: Sequence[str], val_ids: Sequence[str]) -> None:
    """:class:`TrainError` naming the ids if train and validation share any (spec §5.5, row 6)."""
    shared = sorted(set(train_ids) & set(val_ids))
    if shared:
        raise TrainError(f"train and validation share {len(shared)} id(s): {', '.join(shared[:10])}")


def _gpu_available() -> bool:
    return any(d.platform == "gpu" for d in jax.devices())


def env_info(provenance: Mapping[str, Any], hashes: Mapping[str, str], cfg: dict, device: str) -> dict:
    """Everything needed to say exactly what produced a run (logged as ``env.json``)."""
    versions = {"python": platform.python_version()}
    for pkg in PACKAGES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[pkg] = metadata.version(pkg)
    try:
        gpu = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        gpu = None
    return {
        "versions": versions,
        "devices": [str(d) for d in jax.devices()],
        "device": device,
        "gpu": gpu,
        "host": platform.node(),
        "os": platform.platform(),
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "matmul_precision": cfg["train"]["matmul_precision"],
        "deterministic": cfg["train"]["deterministic"],
        "sha256": dict(hashes),
        "optimizer": dict(provenance),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_fold(
    cfg: dict,
    job: Job,
    *,
    tracker: Tracker,
    manifest: Manifest,
    manifest_sha: str,
    cache: Cache,
    paths: MachinePaths,
    device: str = "gpu",
    stop: StopFlag | None = None,
) -> FoldResult:
    """Train (or resume) ``job``'s fold run into its MLflow run; see the module docstring."""
    if job.arm is None or job.lr is None or job.fold is None:
        raise TrainError(f"job {job.run_id}: a fold run needs an arm, a learning rate and a fold")
    if device == "gpu" and not _gpu_available():
        raise TrainError(f"no GPU visible (jax.devices() = {jax.devices()}); pass device='cpu' to train on the CPU")
    placement = jax.default_device(jax.devices("cpu")[0]) if device == "cpu" else contextlib.nullcontext()
    with placement, jax.default_matmul_precision(cfg["train"]["matmul_precision"]):
        return _run(cfg, job, tracker, manifest, manifest_sha, cache, paths, device, stop)


def _run(
    cfg: dict,
    job: Job,
    tracker: Tracker,
    manifest: Manifest,
    manifest_sha: str,
    cache: Cache,
    paths: MachinePaths,
    device: str,
    stop: StopFlag | None,
) -> FoldResult:
    assert job.arm is not None and job.lr is not None and job.fold is not None
    arm, lr, fold, seed = job.arm, job.lr, job.fold, job.fold  # D22: seed = fold, shared by both arms
    t = cfg["train"]
    total, every = t["max_steps"], t["eval_every"]
    train_ids, val_ids = manifest.fold_ids(fold)
    assert_disjoint(train_ids, val_ids)

    identity = {"config_sha256": config_sha256(cfg, arm), "manifest_sha256": manifest_sha, "fold": str(fold)}
    recorded = tracker.get(job.run_id).tags
    changed = [k for k, v in identity.items() if k in recorded and recorded[k] != v]
    if changed:
        raise TrainError(
            f"run {job.run_id} was started with another {', '.join(changed)}; queue a new job for the new settings"
        )

    run_dir = paths.runs_dir / job.run_id
    last_dir, best_dir = run_dir / "checkpoint_last", run_dir / "checkpoint_best"
    run_dir.mkdir(parents=True, exist_ok=True)
    resuming = (last_dir / "state.msgpack").exists()

    m = cfg["model"]
    encoder_file = (
        fetch_encoder(m["encoder_repo"], m["encoder_revision"], m["encoder_sha256"], paths.weights_dir / "encoder")
        if m["pretrained"]
        else None
    )
    size = cfg["data"]["image_size"]
    variables = pretrained_variables(jax.random.key(seed), encoder_file, (size, size))
    o = cfg[f"optim.{arm}"]
    theta_file = fetch_arm_theta(arm, o.get("theta_sha256"), paths.weights_dir)
    tx, provenance = build_optimizer(
        arm,
        lr=lr,
        total_steps=total,
        warmup_frac=t["warmup_frac"],
        weight_decay=o["weight_decay"],
        mult_1d=o.get("mult_1d"),
        clip_norm=o.get("clip_norm"),
        bias_correction=o.get("bias_correction"),
        theta_file=theta_file,
        theta_sha256=o.get("theta_sha256"),
    )
    opt_state = tx.init(variables["params"])
    provenance["opt_state_mb"] = state_nbytes(opt_state) / 2**20
    hashes = {"manifest": manifest_sha, "cache_manifest": cache.meta["manifest_sha256"]}
    if m["pretrained"]:
        hashes["encoder"] = m["encoder_sha256"]
    if "theta_sha256" in o:  # the learned optimizers: celo2_theta, elo_celo2_theta, quant_elo_celo2_theta
        hashes[f"{arm}_theta"] = o["theta_sha256"]

    pending: list[MetricRow] = []
    start, meta = 0, {"best_step": 0, "best_val_dice": -1.0}
    if resuming:
        ck = load_checkpoint(last_dir, {"variables": variables, "opt_state": opt_state})
        variables, opt_state, start, meta = ck["variables"], ck["opt_state"], ck["step"], ck["meta"]
        last_sent: dict[str, int] = {}
        for r in ck["pending"]:
            if r.key not in last_sent:
                last_sent[r.key] = tracker.last_step(job.run_id, r.key)
        tracker.log_rows(job.run_id, [r for r in ck["pending"] if r.step > last_sent[r.key]])
        env_name = f"env_resume_step{start}.json"
    else:
        tracker.set_tags(
            job.run_id,
            {
                **identity,
                "stage": job.stage,
                "dataset": cfg["study"]["dataset"],
                "arm": arm,
                "lr": repr(lr),
                "seed": str(seed),
                "manifest_version": str(manifest.version),
                "git_commit": job.commit,
                "git_dirty": "false",
                "train_ids_sha256": ids_sha256(train_ids),
                "val_ids_sha256": ids_sha256(val_ids),
            },
        )
        if not tracker.get(job.run_id).params:
            tracker.log_params(job.run_id, flatten_config(cfg))
        (run_dir / "config.json").write_text(json.dumps(flatten_config(cfg), indent=1, sort_keys=True) + "\n")
        tracker.log_artifact(job.run_id, run_dir / "config.json")
        env_name = "env.json"
    (run_dir / env_name).write_text(json.dumps(env_info(provenance, hashes, cfg, device), indent=1, default=str))
    tracker.log_artifact(job.run_id, run_dir / env_name)

    loader = TrainLoader(cache, train_ids, batch_size=t["batch_size"], seed=seed, fold=fold)
    lrs = np.asarray(jax.vmap(make_schedule(lr, total, t["warmup_frac"]))(jnp.arange(total)))
    train_step, eval_step = make_train_step(cfg, tx), make_eval_step(cfg)
    state = {"params": variables["params"], "batch_stats": variables["batch_stats"], "opt_state": opt_state}

    def checkpoint(done: int) -> None:
        nonlocal pending
        current = {"params": state["params"], "batch_stats": state["batch_stats"]}
        save_checkpoint(last_dir, current, state["opt_state"], done, pending, meta)
        tracker.log_rows(job.run_id, pending)
        pending = []

    for step, images, labels, _ in loader.iterate(start, total):
        t0 = time.perf_counter()
        state, loss, grad_norm, update_norm = train_step(state, jnp.asarray(images), jnp.asarray(labels))
        loss = float(loss)
        done = step + 1
        if not math.isfinite(loss):
            raise Diverged(
                f"non-finite loss {loss} at step {done} (lr {float(lrs[step]):.3g}); "
                "checkpoint_last/ holds the last validated step"
            )
        pending += [
            MetricRow("train/loss", loss, done),
            MetricRow("train/lr", float(lrs[step]), done),
            MetricRow("train/grad_norm", float(grad_norm), done),
            MetricRow("train/update_norm", float(update_norm), done),
            MetricRow("train/step_ms", 1000.0 * (time.perf_counter() - t0), done),
        ]
        if done % every == 0:
            current = {"params": state["params"], "batch_stats": state["batch_stats"]}
            result = evaluate(eval_step, current, cache, "pool", val_ids, t["eval_batch_size"])
            pending += val_rows(result, done)
            dice = float(summarize_pixels(result.counts)["micro"]["dice"])
            if dice > meta["best_val_dice"]:
                meta = {"best_step": done, "best_val_dice": dice}
                save_checkpoint(best_dir, current, None, done, [])
            checkpoint(done)
        if stop is not None and stop.is_set():
            checkpoint(done)
            raise Stopped(f"run {job.run_id} stopped at step {done}")

    template = {"variables": {"params": state["params"], "batch_stats": state["batch_stats"]}, "opt_state": None}
    best = load_checkpoint(best_dir, template)
    if best["step"] != meta["best_step"]:
        raise TrainError(f"{best_dir} holds step {best['step']}, but the run's best is step {meta['best_step']}")
    final = evaluate(eval_step, best["variables"], cache, "pool", val_ids, t["eval_batch_size"])
    write_per_image(run_dir / "val_per_image.csv", final)
    tracker.log_artifact(job.run_id, run_dir / "val_per_image.csv")
    tracker.log_artifact(job.run_id, best_dir, "checkpoint_best")
    tracker.set_tags(
        job.run_id, {"best_step": str(meta["best_step"]), "best_val_dice": repr(float(meta["best_val_dice"]))}
    )
    return FoldResult(int(meta["best_step"]), float(meta["best_val_dice"]), total)
