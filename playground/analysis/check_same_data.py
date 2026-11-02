"""Did two finished runs use the same data? The check behind the pairing in docs/findings/.

Compares what the runs recorded: the input hashes and seed, the learning rate of every step, and for val
and test the image ids and each image's ground-truth pixels (tp + fn). It then checks the prepared data
folder against the recorded hashes and that the three splits share no image.

The logs can only show that the first batches match: once the optimizers have changed the weights, loss
and gradient differ on any batch. The later batches rest on the loader's ``PCG64([seed, epoch])`` stream
(data.py), which does not depend on the arm.

Usage, from playground/:
    .venv/Scripts/python.exe -I analysis/check_same_data.py runs/celo2/lr0.0001_seed0 runs/adamw/lr0.0001_seed0 ../data/cariesxrays_jax
"""
import csv
import hashlib
import json
import sys
from pathlib import Path


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ground_truth(run_dir: Path, split: str) -> dict[str, int]:
    return {r["image_id"]: int(r["tp"]) + int(r["fn"]) for r in rows(run_dir / f"{split}_per_image.csv")}


def main(a_dir: Path, b_dir: Path, data_dir: Path) -> None:
    a_env, b_env = (json.loads((d / "env.json").read_text()) for d in (a_dir, b_dir))
    a_seed, b_seed = (json.loads((d / "DONE.json").read_text())["seed"] for d in (a_dir, b_dir))
    shared = sorted(a_env["sha256"].keys() & b_env["sha256"].keys())
    differ = [k for k in shared if a_env["sha256"][k] != b_env["sha256"][k]]
    print(f"seeds {a_seed} and {b_seed}; {len(shared)} shared input hashes ({', '.join(shared)}), differing: {differ or 'none'}")

    for split in ("val", "test"):
        a, b = ground_truth(a_dir, split), ground_truth(b_dir, split)
        n_differ = sum(a[i] != b[i] for i in a.keys() & b.keys())
        print(f"{split}: {len(a)} and {len(b)} images, same ids: {a.keys() == b.keys()}, ground truth differs on {n_differ}")

    a_steps, b_steps = rows(a_dir / "steps.csv"), rows(b_dir / "steps.csv")
    same_lr = all(x["lr"] == y["lr"] for x, y in zip(a_steps, b_steps))
    first = next((x["step"] for x, y in zip(a_steps, b_steps) if x["loss"] != y["loss"]), None)
    print(f"steps: {len(a_steps)} and {len(b_steps)}, same lr on every step: {same_lr}, first step with a different loss: {first}")

    index = json.loads((data_dir / "index.json").read_text())
    sizes = {k: len(v) for k, v in index.items()}
    print(f"{data_dir}: {sizes}, {sum(sizes.values()) - len({i for ids in index.values() for i in ids})} images in more than one split")
    for name in ("index.json", "boxes.json"):
        print(f"{name} matches the recorded hash: {hashlib.sha256((data_dir / name).read_bytes()).hexdigest() == a_env['sha256'][name]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
