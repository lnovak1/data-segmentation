"""One training run of the study: an optimizer arm, a learning rate and a seed (spec §6).

``run()`` trains the ResNet18-UNet with two jitted functions of fixed shapes (training crops and whole
evaluation images), validates after every epoch, keeps the best checkpoint by validation micro Dice, and
finishes with one evaluation of the best checkpoint on val and test. Everything goes into the run folder
``runs/<arm>/lr<lr>_seed<seed>/`` (see :mod:`records`):

* a folder with ``DONE.json`` is finished and is returned untouched — unless the keys that define the
  run (:func:`config.run_diff`) changed, which is refused rather than silently reused;
* an unfinished folder resumes after the last finished epoch (``checkpoint_last/``), with the same data
  stream (the loader's randomness is keyed by seed and epoch); rows logged by the unfinished epoch are
  dropped, so a resumed run's records equal an uninterrupted run's. It refuses to resume if the run's
  config keys or any input file's SHA-256 changed, naming them;
* every stop leaves ``FAILED.json`` (a non-finite loss records its step, epoch and learning rate and keeps
  the previous epoch's ``checkpoint_last/``); the next attempt moves it to ``failed_attempts/``. Without
  a ``checkpoint_last/`` nothing was carried over, so the attempt is the run's start: an earlier
  attempt's ``config.cfg`` and ``env.json`` move there too, and new ones are written;
* the evaluated best checkpoint must be the epoch ``epochs.csv`` names as best;
* without a visible GPU the run refuses to start unless ``device="cpu"``;
* each epoch reaches the disk in a safe order (its rows, ``checkpoint_last/``, then ``checkpoint_best/``), so that
  a power cut cannot leave a checkpoint without its rows, and is then copied to ``run.backup_dir``, a folder on
  another disk with the layout of ``run.runs_dir``. To recover from a lost disk, point ``run.runs_dir`` at that
  folder and run the same command. A run refuses to start without the folder; if it goes missing mid-run, the
  run warns and carries on, because stopping would lose more than the backup protects.

Validation loss is the mean over images of the per-image loss; training loss pools Dice over the batch.
Lesion metrics are computed from the saved 8-bit probability maps, so they can be recomputed exactly.

Usage, from playground/:
    python train.py --config config.cfg --arm celo2 [--lr 1e-4] [--seed 0] [--data-dir PATH] [--device gpu|cpu]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from PIL import Image

from segstudy.config import ARMS, RunSpec, apply_xla_flags, load_config, run_diff, machine_paths
from segstudy.legacy.caries_data import TrainLoader, iter_eval, load_split
from segstudy.losses import dice_bce
from segstudy.legacy.lesion_metrics import LESION_COLUMNS, lesion_summary
from segstudy.metrics import pixel_counts, pixel_scores, summarize_pixels
from segstudy.model import UNetResNet18, pretrained_variables
from segstudy.weights import fetch_encoder
from segstudy.optim import build_optimizer, make_schedule, state_nbytes
from segstudy.legacy.records import (EPOCH_COLUMNS, STEP_COLUMNS, RunDir, append_index, backup_run, env_info, read_rows,
                     replace_durably, sha256_file, write_csv)

PER_IMAGE_COLUMNS = ["image_id", "tp", "fp", "fn", "tn", "dice", "iou", "precision", "recall", "loss"]


class TrainError(Exception):
    """The run cannot start or continue; the message says why and what to do."""


def run_dir_for(cfg: dict, spec: RunSpec) -> Path:
    """``runs_dir/<arm>/lr<lr>_seed<seed>`` — the one naming rule, shared with ``sweep.py``."""
    return cfg["run"]["runs_dir"] / spec.arm / spec.name


def backup_dir_for(cfg: dict, spec: RunSpec) -> Path | None:
    """Where the run's second copy goes, or ``None`` when ``run.backup_dir`` is blank."""
    root = cfg["run"]["backup_dir"]
    return root / spec.arm / spec.name if root else None


def _gpu_available() -> bool:
    return any(d.platform == "gpu" for d in jax.devices())


# ------------------------------------------------------------------------------------------- checkpoints

def save_checkpoint(path: Path, variables: dict, opt_state, epoch: int) -> None:
    """Write variables, optimizer state and epoch to ``path/state.msgpack``; see :func:`records.replace_durably`.

    The tree is stored as its flattened leaves: Celo2's optimizer state is a custom pytree, so it is
    restored against the structure of a freshly initialised template (:func:`load_checkpoint`).
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree.leaves({"variables": variables, "opt_state": opt_state})
    blob = serialization.msgpack_serialize({"epoch": epoch,
                                            "leaves": {str(i): np.asarray(x) for i, x in enumerate(leaves)}})
    tmp = path / "state.msgpack.tmp"
    tmp.write_bytes(blob)
    replace_durably(tmp, path / "state.msgpack")


def load_checkpoint(path: Path, template: dict) -> dict:
    """``{"variables", "opt_state", "epoch"}`` restored into the structure of ``template``."""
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
    return {**jax.tree.unflatten(treedef, leaves), "epoch": int(saved["epoch"])}


# ------------------------------------------------------------------------------------------- the run

def _truncate(path: Path, columns: list[str], last_epoch: int) -> None:
    """Keep only the rows of finished epochs: an interrupted epoch would be logged twice, and a last row cut
    short by a power cut, which lacks its final column, would corrupt the record."""
    if path.exists():
        write_csv(path, columns, [r for r in read_rows(path)
                                  if r[columns[-1]] is not None and int(r["epoch"]) <= last_epoch])


def _move_aside(path: Path) -> None:
    """Keep an earlier attempt's record, out of the way: ``failed_attempts/<stem>_<n><suffix>``."""
    attempts = path.parent / "failed_attempts"
    attempts.mkdir(exist_ok=True)
    n = 1
    while (attempts / f"{path.stem}_{n}{path.suffix}").exists():
        n += 1
    os.replace(path, attempts / f"{path.stem}_{n}{path.suffix}")


def _back_up(rd: RunDir, cfg: dict, spec: RunSpec) -> None:
    """Refresh the run's second copy, or warn. The folder is never created here: with its disk gone, that would
    quietly write the "backup" to whichever disk holds the mount point."""
    copy = backup_dir_for(cfg, spec)
    if copy is None:
        return
    try:
        if not cfg["run"]["backup_dir"].is_dir():
            raise OSError("the folder is gone")
        backup_run(rd.path, copy)
    except OSError as e:
        print(f"WARNING: {rd.path} was not copied to its backup {copy}: {e}", file=sys.stderr, flush=True)


def config_mismatch(run_dir: Path, cfg: dict, arm: str) -> list[str]:
    """Keys that define this run (:func:`config.run_diff`) and differ between ``cfg`` and the run's snapshot."""
    return run_diff(load_config(Path(run_dir) / "config.cfg"), cfg, arm)


def run(cfg: dict, spec: RunSpec, *, config_path: Path, data_dir: Path, device: str = "gpu") -> Path:
    """Train (or resume, or skip) one run and return its folder; see the module docstring."""
    run_dir = run_dir_for(cfg, spec)
    if (run_dir / "DONE.json").exists():
        changed = config_mismatch(run_dir, cfg, spec.arm)
        if changed:
            raise TrainError(f"{run_dir} finished with a different config ({', '.join(changed)}); "
                             "use another run.runs_dir for the new settings")
        return run_dir
    rd = RunDir(run_dir)
    if (rd.path / "FAILED.json").exists():  # an earlier attempt's record: keep it, out of the way
        _move_aside(rd.path / "FAILED.json")
    try:
        if device == "gpu" and not _gpu_available():
            raise TrainError(f"no GPU visible (jax.devices() = {jax.devices()}); pass --device cpu to train on the CPU")
        backup = cfg["run"]["backup_dir"]
        if backup is not None and not backup.is_dir():
            raise TrainError(f"the backup folder {backup} does not exist: connect its disk, create the folder, "
                             "or blank run.backup_dir")
        placement = jax.default_device(jax.devices("cpu")[0]) if device == "cpu" else contextlib.nullcontext()
        with placement, jax.default_matmul_precision(cfg["train"]["matmul_precision"]):
            _train(cfg, spec, Path(config_path), Path(data_dir), rd, device)
    except BaseException as e:  # every stop leaves FAILED.json (spec §8); a non-finite loss already wrote its own
        if not (rd.path / "FAILED.json").exists():
            rd.mark_failed(f"{type(e).__name__}: {e}", {"epochs_logged": rd.epochs_logged()})
        raise
    return run_dir


def _train(cfg: dict, spec: RunSpec, config_path: Path, data_dir: Path, rd: RunDir, device: str) -> None:
    t_cfg, d_cfg = cfg["train"], cfg["data"]
    last = rd.path / "checkpoint_last"
    resuming = (last / "state.msgpack").exists()
    if not resuming:  # an earlier attempt without a checkpoint carried nothing over: this one is the start
        for name in ("config.cfg", "env.json"):
            if (rd.path / name).exists():
                _move_aside(rd.path / name)
        rd.write_config(config_path)
    changed = config_mismatch(rd.path, cfg, spec.arm)
    if changed:
        raise TrainError(f"{rd.path}: its config.cfg differs from the config given ({', '.join(changed)}); "
                         "restore it or start a new run folder")

    train_split, val_split, test_split = (load_split(data_dir, s) for s in ("train", "val", "test"))
    loader = TrainLoader(*train_split, crop=d_cfg["crop"], lesion_prob=d_cfg["lesion_crop_prob"],
                         batch_size=t_cfg["batch_size"], seed=spec.seed)
    if loader.steps_per_epoch == 0:
        raise TrainError(f"{len(train_split[1])} training images is fewer than one batch of {t_cfg['batch_size']}")
    total_steps = t_cfg["epochs"] * loader.steps_per_epoch
    schedule = make_schedule(spec.lr, total_steps, t_cfg["warmup_frac"])
    lrs = np.asarray(jax.vmap(schedule)(jnp.arange(total_steps)))  # the logged lr of every step, computed once
    m_cfg, o_cfg = cfg["model"], cfg[f"optim.{spec.arm}"]
    encoder_file = (
        fetch_encoder(m_cfg["encoder_repo"], m_cfg["encoder_revision"], m_cfg["encoder_sha256"],
                      machine_paths().weights_dir / "encoder")
        if m_cfg["pretrained"] else None
    )
    variables = pretrained_variables(jax.random.key(spec.seed), encoder_file)
    tx, provenance = build_optimizer(
        spec.arm, lr=spec.lr, total_steps=total_steps, warmup_frac=t_cfg["warmup_frac"],
        weight_decay=o_cfg["weight_decay"], mult_1d=o_cfg.get("mult_1d"), theta_file=o_cfg.get("theta"),
        theta_sha256=o_cfg.get("theta_sha256"),
    )
    opt_state = tx.init(variables["params"])

    provenance["opt_state_mb"] = state_nbytes(opt_state) / 2**20

    last_epoch = 0
    if resuming:
        try:
            ck = load_checkpoint(last, {"variables": variables, "opt_state": opt_state})
        except ValueError as e:  # what msgpack raises for a damaged file
            copy = backup_dir_for(cfg, spec)
            restore = f"; replace {rd.path} with its backup, {copy}" if copy else ""
            raise TrainError(f"{last / 'state.msgpack'} cannot be read ({e}){restore}") from e
        variables, opt_state, last_epoch = ck["variables"], ck["opt_state"], ck["epoch"]
    for name, columns in (("steps.csv", STEP_COLUMNS), ("epochs.csv", EPOCH_COLUMNS)):
        _truncate(rd.path / name, columns, last_epoch)  # rows of an unfinished epoch would be logged twice
    start_epoch, best_dice, best_epoch = last_epoch + 1, -1.0, 0
    for row in read_rows(rd.path / "epochs.csv"):
        if float(row["val_dice_micro"]) > best_dice:
            best_dice, best_epoch = float(row["val_dice_micro"]), int(row["epoch"])
    if best_epoch and best_epoch == last_epoch:
        # the best epoch is the last one, so both checkpoints hold its weights; a stop between the two saves
        # may have left checkpoint_best behind
        shutil.copytree(last, rd.path / "checkpoint_best", dirs_exist_ok=True)

    hashes = {p.name: sha256_file(p) for p in sorted(data_dir.glob("images_*.npy"))}
    hashes |= {name: sha256_file(data_dir / name) for name in ("index.json", "boxes.json")}
    if spec.arm == "celo2":
        hashes["celo2_theta"] = cfg["optim.celo2"]["theta_sha256"]  # build_optimizer checked the file against it
    if cfg["model"]["pretrained"]:
        hashes["encoder"] = cfg["model"]["encoder_sha256"]
    flags = {"matmul_precision": t_cfg["matmul_precision"], "deterministic": t_cfg["deterministic"],
             "XLA_FLAGS": os.environ.get("XLA_FLAGS"), "device": device, "data_dir": str(data_dir),
             "backup_dir": cfg["run"]["backup_dir"], "steps_per_epoch": loader.steps_per_epoch,
             "resumed_at_epoch": start_epoch if resuming else None}
    if resuming:  # the inputs must be the ones this run started with
        started = json.loads((rd.path / "env.json").read_text())["sha256"]
        differ = sorted(k for k in hashes if k in started and started[k] != hashes[k])
        if differ:
            raise TrainError(f"{rd.path}: inputs changed since this run started ({', '.join(differ)}); "
                             "restore them or start a new run folder")
        rd.write_json(f"env_resume_epoch{start_epoch}.json", env_info(hashes, flags, provenance))
    else:
        rd.write_json("env.json", env_info(hashes, flags, provenance))

    model = UNetResNet18()
    bce_w, dice_w, threshold = cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"], t_cfg["threshold"]

    def loss_fn(params, batch_stats, images, masks):
        logits, updates = model.apply({"params": params, "batch_stats": batch_stats}, images, True,
                                      mutable=["batch_stats"])
        return dice_bce(logits, masks, bce_w, dice_w), updates["batch_stats"]

    @partial(jax.jit, donate_argnums=0)
    def train_step(state, images, masks):
        (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state["params"], state["batch_stats"], images, masks)
        updates, new_opt = tx.update(grads, state["opt_state"], state["params"])
        new_state = {"params": optax.apply_updates(state["params"], updates), "batch_stats": batch_stats,
                     "opt_state": new_opt}
        return new_state, loss, optax.tree.norm(grads), optax.tree.norm(updates)

    @jax.jit
    def eval_step(variables, images, masks):
        logits = model.apply(variables, images, False)
        probs_u8 = jnp.round(jax.nn.sigmoid(logits[..., 0]) * 255.0).astype(jnp.uint8)
        losses = jax.vmap(lambda lg, m: dice_bce(lg[None], m[None], bce_w, dice_w))(logits, masks)
        return probs_u8, pixel_counts(logits, masks, threshold), losses

    dev = jax.devices("cpu")[0] if device == "cpu" else jax.devices()[0]
    state = {"params": variables["params"], "batch_stats": variables["batch_stats"], "opt_state": opt_state}
    step = (start_epoch - 1) * loader.steps_per_epoch
    for epoch in range(start_epoch, t_cfg["epochs"] + 1):
        t0, train_losses = time.perf_counter(), []
        for images, masks in loader.epoch(epoch):
            t_step, lr = time.perf_counter(), float(lrs[step])
            state, loss, grad_norm, update_norm = train_step(state, jnp.asarray(images), jnp.asarray(masks))
            loss, step = float(loss), step + 1
            if not math.isfinite(loss):
                rd.mark_failed(f"non-finite loss {loss} at step {step}", {"step": step, "epoch": epoch, "lr": lr})
                raise TrainError(f"{rd.path}: non-finite loss at step {step} (epoch {epoch}); see FAILED.json")
            rd.append_step({"step": step, "epoch": epoch, "lr": lr, "loss": loss, "grad_norm": float(grad_norm),
                            "update_norm": float(update_norm), "step_ms": 1000.0 * (time.perf_counter() - t_step)})
            train_losses.append(loss)
        train_seconds = time.perf_counter() - t0
        variables = {"params": state["params"], "batch_stats": state["batch_stats"]}
        pix, val_loss = _validate(eval_step, variables, val_split, t_cfg["eval_batch_size"])
        stats = dev.memory_stats() or {}
        rd.append_epoch({
            "epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss,
            **{f"val_{k}_{agg}": pix[agg][k] for agg in ("micro", "mean") for k in ("dice", "iou", "precision", "recall")},
            "epoch_seconds": time.perf_counter() - t0,
            "images_per_sec": loader.steps_per_epoch * t_cfg["batch_size"] / train_seconds,
            "peak_mem_mb": stats["peak_bytes_in_use"] / 2**20 if "peak_bytes_in_use" in stats else ""})
        rd.sync_records()
        save_checkpoint(rd.path / "checkpoint_last", variables, state["opt_state"], epoch)
        if pix["micro"]["dice"] > best_dice:
            best_dice, best_epoch = pix["micro"]["dice"], epoch
            save_checkpoint(rd.path / "checkpoint_best", variables, state["opt_state"], epoch)
        _back_up(rd, cfg, spec)

    best = load_checkpoint(rd.path / "checkpoint_best", {"variables": variables, "opt_state": state["opt_state"]})
    if best["epoch"] != best_epoch:
        raise TrainError(f"{rd.path}: checkpoint_best holds epoch {best['epoch']}, but epochs.csv's best is "
                         f"epoch {best_epoch}; the records would not match the evaluated weights")
    results = {name: _final_evaluation(rd, name, split, eval_step, best["variables"], t_cfg, best["epoch"])
               for name, split in (("val", val_split), ("test", test_split))}
    epochs_rows = read_rows(rd.path / "epochs.csv")
    row = {"run_dir": str(rd.path), "arm": spec.arm, "lr": spec.lr, "weight_decay": cfg[f"optim.{spec.arm}"]["weight_decay"],
           "seed": spec.seed, "epochs": t_cfg["epochs"], "best_epoch": best_epoch, "best_val_dice": best_dice,
           "final_val_dice": float(epochs_rows[-1]["val_dice_micro"]),
           "test_dice": results["test"]["pixel"]["micro"]["dice"],
           "total_seconds": sum(float(r["epoch_seconds"]) for r in epochs_rows)}
    append_index(cfg["run"]["results_dir"], row)
    rd.mark_done({**row, "val": results["val"], "test": results["test"]})
    _back_up(rd, cfg, spec)


def _validate(eval_step, variables: dict, split: tuple, batch_size: int) -> tuple[dict, float]:
    """Per-epoch validation: the pixel summary and the mean per-image loss (no maps leave the device)."""
    _, counts, losses = _evaluate(eval_step, variables, split, batch_size)
    return summarize_pixels(counts), float(np.mean(losses))


def _evaluate(eval_step, variables: dict, split: tuple, batch_size: int, out_dir: Path | None = None):
    """Run ``eval_step`` over a split; return ``(ids, counts N×4, losses N)``; write 8-bit maps to ``out_dir``."""
    images, ids, boxes = split
    all_ids, counts, losses = [], [], []
    for batch_ids, imgs, masks, real in iter_eval(images, ids, boxes, batch_size):
        probs_u8, c, lv = eval_step(variables, jnp.asarray(imgs), jnp.asarray(masks))
        counts.append(np.asarray(c)[:real])
        losses.append(np.asarray(lv)[:real])
        all_ids += batch_ids
        if out_dir is not None:
            for image_id, prob in zip(batch_ids, np.asarray(probs_u8)[:real]):
                Image.fromarray(prob).save(out_dir / f"{image_id}.png")
    return all_ids, np.concatenate(counts), np.concatenate(losses)


def _final_evaluation(rd: RunDir, name: str, split: tuple, eval_step, variables: dict, t_cfg: dict,
                      checkpoint_epoch: int) -> dict:
    """Evaluate the best checkpoint on one split and write its per-image, lesion and summary records."""
    pred_dir = rd.path / f"predictions_{name}"
    pred_dir.mkdir(exist_ok=True)
    ids, counts, losses = _evaluate(eval_step, variables, split, t_cfg["eval_batch_size"], out_dir=pred_dir)
    rows = [{"image_id": image_id, "tp": int(c[0]), "fp": int(c[1]), "fn": int(c[2]), "tn": int(c[3]),
             **pixel_scores(*c[:3]), "loss": float(loss)} for image_id, c, loss in zip(ids, counts, losses)]
    write_csv(rd.path / f"{name}_per_image.csv", PER_IMAGE_COLUMNS, rows)

    def maps():
        for image_id in ids:
            with Image.open(pred_dir / f"{image_id}.png") as im:
                yield image_id, np.array(im), split[2][image_id]

    lesion, lesion_rows = lesion_summary(maps())
    write_csv(rd.path / f"{name}_lesions.csv", LESION_COLUMNS, lesion_rows)
    summary = {"split": name, "n_images": len(ids), "checkpoint_epoch": checkpoint_epoch,
               "threshold": t_cfg["threshold"], "loss": float(np.mean(losses)),
               "pixel": summarize_pixels(counts), "lesion": lesion}
    rd.write_json(f"{name}_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.cfg"))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--lr", type=float, help="default: the first value of the arm's lr list")
    parser.add_argument("--seed", type=int, help="default: the first value of run.seeds")
    parser.add_argument("--data-dir", type=Path, help="default: data.dir from the config")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    apply_xla_flags(cfg)  # before the first JAX computation
    spec = RunSpec(args.arm, args.lr if args.lr is not None else cfg[f"optim.{args.arm}"]["lr"][0],
                   args.seed if args.seed is not None else cfg["run"]["seeds"][0])
    print(run(cfg, spec, config_path=args.config, data_dir=args.data_dir or cfg["data"]["dir"], device=args.device))


if __name__ == "__main__":
    main()
