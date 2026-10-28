"""One training run of the study: an optimizer arm, a learning rate and a seed (spec §6).

``run()`` trains the ResNet18-UNet with two jitted functions of fixed shapes (training crops and whole
evaluation images), validates after every epoch, keeps the best checkpoint by validation micro Dice, and
finishes with one evaluation of the best checkpoint on val and test. Everything goes into the run folder
``runs/<arm>/lr<lr>_seed<seed>/`` (see :mod:`records`):

* a folder with ``DONE.json`` is finished and is returned untouched;
* a folder with ``checkpoint_last/`` but no ``DONE.json`` resumes after the last finished epoch, with the
  same data stream (the loader's randomness is keyed by seed and epoch), and refuses to resume if
  ``config.cfg`` changed since the run started, naming the differing keys;
* a non-finite loss stops the run with ``FAILED.json`` (step, epoch, learning rate); ``checkpoint_last/``
  of the previous epoch is kept;
* without a visible GPU the run refuses to start unless ``device="cpu"``.

Validation loss is the mean over images of the per-image loss; training loss pools Dice over the batch.
Lesion metrics are computed from the saved 8-bit probability maps, so they can be recomputed exactly.

Usage, from playground/:
    python train.py --config config.cfg --arm celo2 [--lr 1e-4] [--seed 0] [--data-dir PATH] [--device gpu|cpu]
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from PIL import Image

from config import RunSpec, apply_xla_flags, config_diff, load_config
from data import TrainLoader, iter_eval, load_split
from losses import dice_bce
from metrics import LESION_COLUMNS, lesion_summary, pixel_counts, summarize_pixels
from model import UNetResNet18, pretrained_variables
from optim import build_optimizer, make_schedule
from records import RunDir, append_index, env_info, sha256_file

PER_IMAGE_COLUMNS = ["image_id", "tp", "fp", "fn", "tn", "dice", "iou", "precision", "recall", "loss"]


class TrainError(Exception):
    """The run cannot start or continue; the message says why and what to do."""


def run_dir_for(cfg: dict, spec: RunSpec) -> Path:
    """``runs_dir/<arm>/lr<lr>_seed<seed>`` — the one naming rule, shared with ``sweep.py``."""
    return cfg["run"]["runs_dir"] / spec.arm / spec.name


def _gpu_available() -> bool:
    return any(d.platform == "gpu" for d in jax.devices())


# ------------------------------------------------------------------------------------------- checkpoints

def save_checkpoint(path: Path, variables: dict, opt_state, epoch: int) -> None:
    """Write variables, optimizer state and epoch to ``path/state.msgpack`` (atomically).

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
    os.replace(tmp, path / "state.msgpack")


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


# ------------------------------------------------------------------------------------------- csv helpers

def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _truncate(path: Path, last_epoch: int) -> None:
    """Drop rows logged after ``last_epoch`` (an interrupted epoch) so a resume does not duplicate them."""
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, [r for r in reader if int(r["epoch"]) <= last_epoch]
    _write_csv(path, columns, rows)


# ------------------------------------------------------------------------------------------- the run

def run(cfg: dict, spec: RunSpec, *, config_path: Path, data_dir: Path, device: str = "gpu") -> Path:
    """Train (or resume, or skip) one run and return its folder; see the module docstring."""
    if device == "gpu" and not _gpu_available():
        raise TrainError(f"no GPU visible (jax.devices() = {jax.devices()}); pass --device cpu to train on the CPU")
    run_dir = run_dir_for(cfg, spec)
    if (run_dir / "DONE.json").exists():
        return run_dir
    placement = jax.default_device(jax.devices("cpu")[0]) if device == "cpu" else contextlib.nullcontext()
    with placement, jax.default_matmul_precision(cfg["train"]["matmul_precision"]):
        _train(cfg, spec, Path(config_path), Path(data_dir), RunDir(run_dir), device)
    return run_dir


def _train(cfg: dict, spec: RunSpec, config_path: Path, data_dir: Path, rd: RunDir, device: str) -> None:
    t_cfg, d_cfg = cfg["train"], cfg["data"]
    snapshot = rd.path / "config.cfg"
    if snapshot.exists():
        changed = config_diff(load_config(snapshot, base_dir=config_path.parent), cfg)
        if changed:
            raise TrainError(f"{rd.path}: config.cfg changed since this run started ({', '.join(changed)}); "
                             "restore it or start a new run folder")
    else:
        rd.write_config(config_path)

    train_split, val_split, test_split = (load_split(data_dir, s) for s in ("train", "val", "test"))
    loader = TrainLoader(*train_split, crop=d_cfg["crop"], lesion_prob=d_cfg["lesion_crop_prob"],
                         batch_size=t_cfg["batch_size"], seed=spec.seed)
    if loader.steps_per_epoch == 0:
        raise TrainError(f"{len(train_split[1])} training images is fewer than one batch of {t_cfg['batch_size']}")
    total_steps = t_cfg["epochs"] * loader.steps_per_epoch
    schedule = make_schedule(spec.lr, total_steps, t_cfg["warmup_frac"])
    variables = pretrained_variables(jax.random.key(spec.seed), cfg)
    tx, provenance = build_optimizer(cfg, spec.arm, spec.lr, total_steps)
    opt_state = tx.init(variables["params"])

    start_epoch, best_dice, best_epoch = 1, -1.0, 0
    if (rd.path / "checkpoint_last").exists():
        ck = load_checkpoint(rd.path / "checkpoint_last", {"variables": variables, "opt_state": opt_state})
        variables, opt_state, start_epoch = ck["variables"], ck["opt_state"], ck["epoch"] + 1
        for name in ("steps.csv", "epochs.csv"):
            _truncate(rd.path / name, ck["epoch"])
        for row in _read_rows(rd.path / "epochs.csv"):
            if float(row["val_dice_micro"]) > best_dice:
                best_dice, best_epoch = float(row["val_dice_micro"]), int(row["epoch"])

    hashes = {p.name: sha256_file(p) for p in sorted(data_dir.glob("images_*.npy"))}
    hashes |= {name: sha256_file(data_dir / name) for name in ("index.json", "boxes.json")}
    if spec.arm == "celo2":
        hashes["celo2_theta"] = sha256_file(cfg["optim.celo2"]["theta"])
    if cfg["model"]["pretrained"]:
        hashes["encoder"] = cfg["model"]["encoder_sha256"]
    flags = {"matmul_precision": t_cfg["matmul_precision"], "deterministic": t_cfg["deterministic"],
             "XLA_FLAGS": os.environ.get("XLA_FLAGS"), "device": device, "data_dir": str(data_dir),
             "steps_per_epoch": loader.steps_per_epoch, "resumed_at_epoch": start_epoch if start_epoch > 1 else None}
    rd.write_env(env_info(hashes, flags, provenance)) if start_epoch == 1 else \
        rd.write_json(f"env_resume_epoch{start_epoch}.json", env_info(hashes, flags, provenance))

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
            t_step, lr = time.perf_counter(), float(schedule(step))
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
        _, counts, val_losses = _evaluate(eval_step, variables, val_split, t_cfg["eval_batch_size"])
        pix = summarize_pixels(counts)
        stats = dev.memory_stats() or {}
        rd.append_epoch({
            "epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": float(np.mean(val_losses)),
            **{f"val_{k}_{agg}": pix[agg][k] for agg in ("micro", "mean") for k in ("dice", "iou", "precision", "recall")},
            "epoch_seconds": time.perf_counter() - t0,
            "images_per_sec": loader.steps_per_epoch * t_cfg["batch_size"] / train_seconds,
            "peak_mem_mb": stats["peak_bytes_in_use"] / 2**20 if "peak_bytes_in_use" in stats else ""})
        save_checkpoint(rd.path / "checkpoint_last", variables, state["opt_state"], epoch)
        if pix["micro"]["dice"] > best_dice:
            best_dice, best_epoch = pix["micro"]["dice"], epoch
            save_checkpoint(rd.path / "checkpoint_best", variables, state["opt_state"], epoch)

    best = load_checkpoint(rd.path / "checkpoint_best", {"variables": variables, "opt_state": state["opt_state"]})
    results = {name: _final_evaluation(rd, name, split, eval_step, best["variables"], t_cfg, best["epoch"])
               for name, split in (("val", val_split), ("test", test_split))}
    epochs_rows = _read_rows(rd.path / "epochs.csv")
    row = {"run_dir": str(rd.path), "arm": spec.arm, "lr": spec.lr, "weight_decay": cfg[f"optim.{spec.arm}"]["weight_decay"],
           "seed": spec.seed, "epochs": t_cfg["epochs"], "best_epoch": best_epoch, "best_val_dice": best_dice,
           "final_val_dice": float(epochs_rows[-1]["val_dice_micro"]),
           "test_dice": results["test"]["pixel"]["micro"]["dice"],
           "total_seconds": sum(float(r["epoch_seconds"]) for r in epochs_rows)}
    append_index(cfg["run"]["results_dir"], row)
    rd.mark_done({**row, "val": results["val"], "test": results["test"]})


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
    rows = []
    for image_id, c, loss in zip(ids, counts, losses):
        s = summarize_pixels(c[None])["micro"]
        rows.append({"image_id": image_id, "tp": int(c[0]), "fp": int(c[1]), "fn": int(c[2]), "tn": int(c[3]),
                     **s, "loss": float(loss)})
    _write_csv(rd.path / f"{name}_per_image.csv", PER_IMAGE_COLUMNS, rows)

    def maps():
        for image_id in ids:
            with Image.open(pred_dir / f"{image_id}.png") as im:
                yield image_id, np.array(im), split[2][image_id]

    lesion, lesion_rows = lesion_summary(maps())
    _write_csv(rd.path / f"{name}_lesions.csv", LESION_COLUMNS, lesion_rows)
    summary = {"split": name, "n_images": len(ids), "checkpoint_epoch": checkpoint_epoch,
               "threshold": t_cfg["threshold"], "loss": float(np.mean(losses)),
               "pixel": summarize_pixels(counts), "lesion": lesion}
    rd.write_json(f"{name}_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.cfg"))
    parser.add_argument("--arm", required=True, choices=("celo2", "adamw"))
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
