"""Tests for group-disjoint, lesion-stratified splits (dentseg.data.splits)."""
import json
import random
from collections import Counter

import pytest

from dentseg.data.splits import (STRATA, SplitLeakError, assert_group_disjoint, lesion_stratum, load_splits,
                                 make_splits)


def toy(seed: int = 7):
    """2,000 images: ~1 % with 0 boxes, 40 % 1, 40 % 2–3, 19 % 4+; 85 % singleton groups."""
    rng = random.Random(seed)
    ids = [f"{i:06d}" for i in range(2000)]
    n_boxes = {}
    for i in ids:
        r = rng.random()
        n_boxes[i] = 0 if r < 0.01 else 1 if r < 0.41 else rng.choice([2, 3]) if r < 0.81 else rng.randint(4, 9)
    groups, k, g = {}, 0, 0
    while k < len(ids):
        size = 1 if rng.random() < 0.85 else rng.randint(2, 4)
        for i in ids[k:k + size]:
            groups[i] = f"g{g:05d}"
        k += size
        g += 1
    return groups, n_boxes


def by_group(groups):
    out = {}
    for i, g in groups.items():
        out.setdefault(g, []).append(i)
    return out


G, NB = toy()


def splits(seed=20261011):
    return make_splits(G, NB, n_test=400, n_val=200, n_priority=80, seed=seed)


def test_group_disjoint():
    assert_group_disjoint(splits(), G)


def test_sizes_near_targets():
    s = splits()
    assert abs(len(s["test"]) - 400) <= 4 and abs(len(s["val"]) - 200) <= 4
    assert len(s["train"]) + len(s["val"]) + len(s["test"]) == 2000


def test_stratum_shares_preserved():
    s = splits()
    overall = Counter(lesion_stratum(NB[i]) for i in NB)
    test = Counter(lesion_stratum(NB[i]) for i in s["test"])
    for st in STRATA:
        assert abs(test[st] / len(s["test"]) - overall[st] / 2000) <= 0.03


def test_priority_subset_exact_size():
    s = splits()
    assert set(s["test_expert_priority"]) <= set(s["test"])
    assert len(s["test_expert_priority"]) == 80 == len(set(s["test_expert_priority"]))


def test_deterministic():
    assert splits(seed=1) == splits(seed=1) and splits(seed=1)["test"] != splits(seed=2)["test"]


def test_big_group_kept_whole():
    groups = dict(G)
    big = [i for i in sorted(NB) if NB[i] >= 4][:30]
    for i in big:
        groups[i] = "gBIG"
    s = make_splits(groups, NB, n_test=400, n_val=200, n_priority=80)
    where = {name for name in ("train", "val", "test") for i in big if i in s[name]}
    assert len(where) == 1
    assert_group_disjoint(s, groups)


def test_leak_raises():
    s = splits()
    gid, members = next((k, v) for k, v in by_group(G).items() if len(v) > 1 and v[0] in s["train"])
    s["train"].remove(members[0])
    s["val"].append(members[0])
    with pytest.raises(SplitLeakError, match=gid):
        assert_group_disjoint(s, G)


def test_load_splits_checks_disjointness(tmp_path):
    s = splits()
    gid, members = next((k, v) for k, v in by_group(G).items() if len(v) > 1 and v[0] in s["train"])
    s["train"].remove(members[0])
    s["test"].append(members[0])
    (tmp_path / "splits.json").write_text(json.dumps(s))
    (tmp_path / "groups.json").write_text(json.dumps(G))
    with pytest.raises(SplitLeakError):
        load_splits(tmp_path)
