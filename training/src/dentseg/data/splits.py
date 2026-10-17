"""Group-disjoint, lesion-stratified train/val/test splits — and the guard that enforces them.

**The hard rule:** no patient may appear in more than one of train, val and test. Patients
are represented by the inferred groups of :mod:`dentseg.data.grouping`, so splits allocate
**whole groups**, never single images. :func:`assert_group_disjoint` raises
:class:`SplitLeakError` naming every offending group, and :func:`load_splits` — the only way
the training code reads splits — runs that check every time.

**Stratification.** Images are binned by lesion count (``"0"``, ``"1"``, ``"2-3"``, ``"4+"``)
so that every split has the same mix of easy and hard images; a group takes the stratum of
its image with the most boxes. Within each stratum, groups are shuffled with a seeded RNG
and dealt to test until its quota is met, then to val, then to train. A group larger than
the remaining quota is still assigned whole, so totals may overshoot by less than one group.

**Sizes.** test = 1,200 (20 %, the ratio used by the CariesXrays paper), val = 600, train =
the rest. ``test_expert_priority`` is a stratified random subset of 250 test images, in the
order the expert annotator should work through them.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

STRATA = ("0", "1", "2-3", "4+")
DEFAULT_SEED = 20261011


class SplitLeakError(Exception):
    """A patient group appears in more than one split (or priority ids fall outside test)."""


def lesion_stratum(n_boxes: int) -> str:
    """Bin a lesion count into one of :data:`STRATA`."""
    if n_boxes == 0:
        return "0"
    if n_boxes == 1:
        return "1"
    if n_boxes <= 3:
        return "2-3"
    return "4+"


def make_splits(groups: dict[str, str], n_boxes: dict[str, int], n_test: int = 1200, n_val: int = 600,
                n_priority: int = 250, seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    """Allocate whole groups to train/val/test per stratum; pick the expert priority subset."""
    members: dict[str, list[str]] = {}
    for image_id, g in groups.items():
        members.setdefault(g, []).append(image_id)
    group_stratum = {g: lesion_stratum(max(n_boxes[i] for i in ids)) for g, ids in members.items()}
    image_stratum = {i: group_stratum[groups[i]] for i in groups}
    n_images = len(groups)
    rng = random.Random(seed)

    assignment: dict[str, str] = {}
    for s in STRATA:
        gs = sorted(g for g, st in group_stratum.items() if st == s)
        rng.shuffle(gs)
        share = sum(1 for i in image_stratum.values() if i == s) / n_images
        quota_test, quota_val = round(n_test * share), round(n_val * share)
        counts = Counter()
        for g in gs:
            target = "test" if counts["test"] < quota_test else "val" if counts["val"] < quota_val else "train"
            assignment[g] = target
            counts[target] += len(members[g])

    out = {name: sorted(i for i in groups if assignment[groups[i]] == name) for name in ("train", "val", "test")}

    test_by_stratum = {s: sorted(i for i in out["test"] if image_stratum[i] == s) for s in STRATA}
    chosen: dict[str, list[str]] = {}
    for s in STRATA:
        n = round(n_priority * len(test_by_stratum[s]) / max(1, len(out["test"])))
        chosen[s] = rng.sample(test_by_stratum[s], min(n, len(test_by_stratum[s])))
    largest = max(STRATA, key=lambda s: len(test_by_stratum[s]))
    total = sum(len(v) for v in chosen.values())
    if total > n_priority:
        chosen[largest] = chosen[largest][: len(chosen[largest]) - (total - n_priority)]
    elif total < n_priority:
        spare = [i for i in test_by_stratum[largest] if i not in set(chosen[largest])]
        chosen[largest] += rng.sample(spare, min(n_priority - total, len(spare)))
    priority = [i for s in STRATA for i in chosen[s]]
    rng.shuffle(priority)
    out["test_expert_priority"] = priority
    return out


def assert_group_disjoint(splits: dict[str, list[str]], groups: dict[str, str]) -> None:
    """Raise :class:`SplitLeakError` if any group spans splits or priority ⊄ test."""
    seen: dict[str, set[str]] = {}
    for name in ("train", "val", "test"):
        for i in splits[name]:
            seen.setdefault(groups[i], set()).add(name)
    leaks = sorted(g for g, names in seen.items() if len(names) > 1)
    if leaks:
        detail = ", ".join(f"{g} in {sorted(seen[g])}" for g in leaks)
        raise SplitLeakError(f"patient groups appear in more than one split: {detail}")
    outside = sorted(set(splits.get("test_expert_priority", [])) - set(splits["test"]))
    if outside:
        raise SplitLeakError(f"test_expert_priority ids not in test: {', '.join(outside)}")


def write_splits(data_dir: Path, seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    """Make splits from ``groups.json`` + ``boxes.json``; write ``splits.json`` and the report."""
    data_dir = Path(data_dir)
    groups = json.loads((data_dir / "groups.json").read_text())
    n_boxes = {i: len(b) for i, b in json.loads((data_dir / "boxes.json").read_text()).items()}
    splits = make_splits(groups, n_boxes, seed=seed)
    assert_group_disjoint(splits, groups)
    (data_dir / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")
    report_path = data_dir / "prep_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["splits"] = {
        name: {"images": len(ids), "groups": len({groups[i] for i in ids}),
               "by_stratum": dict(Counter(lesion_stratum(n_boxes[i]) for i in ids))}
        for name, ids in splits.items()
    }
    report["splits_seed"] = seed
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return splits


def load_splits(data_dir: Path) -> dict[str, list[str]]:
    """Read ``splits.json`` and verify it against ``groups.json``. The only way to load splits."""
    data_dir = Path(data_dir)
    splits = json.loads((data_dir / "splits.json").read_text())
    assert_group_disjoint(splits, json.loads((data_dir / "groups.json").read_text()))
    return splits
