"""The split manifest and its guards (spec §5.2, §5.4, §5.5 rows 1–2; D05–D08)."""

import dataclasses
import json
from collections import Counter

import pytest

from segstudy.data.manifest import (
    BINS,
    Manifest,
    ManifestError,
    dropped_for_test,
    groups_from_links,
    load_manifest,
    make_folds,
    person_bins,
    sample_pool,
    validate_manifest,
    write_manifest,
)
from segstudy.hashing import sha256_file


def test_bins_use_median_of_positive_fractions():
    bins, m = person_bins({"a": 0.0, "b": 0.1, "c": 0.3, "d": 0.5})
    assert m == 0.3 and bins == {"a": "none", "b": "small", "c": "large", "d": "large"}


def test_sample_pool_largest_remainder_and_seed():
    bins = {f"{i:03d}": BINS[i % 3] for i in range(300)}
    pool = sample_pool(bins, 100, 20261107)
    assert len(pool) == 100 and pool == sorted(pool) and len(set(pool)) == 100
    assert pool == sample_pool(bins, 100, 20261107) and pool != sample_pool(bins, 100, 1)
    assert Counter(bins[i] for i in pool) == {"none": 34, "small": 33, "large": 33}


def test_sample_pool_refuses_more_than_available():
    with pytest.raises(ManifestError, match="10"):
        sample_pool({"a": "none", "b": "small"}, 10, 0)


def test_groups_are_connected_components():
    g = groups_from_links(["a", "b", "c", "d"], [("a", "b"), ("c", "b")])
    assert g == {"a": "a", "b": "a", "c": "a", "d": "d"}


def test_pool_images_chained_to_a_test_image_are_dropped():
    # b is a burst of a, a of the test image t; b and t are not linked directly. c-d touch no test image.
    links = [("a", "t"), ("b", "a"), ("c", "d"), ("e", "u"), ("e", "t")]
    got = dropped_for_test(["a", "b", "c", "d", "e"], ["t", "u"], links)
    assert got == {"a": "t", "b": "t", "e": "t"}  # each dropped image names the smallest test id of its group


def test_groups_refuse_unknown_ids():
    with pytest.raises(ManifestError, match="zz"):
        groups_from_links(["a"], [("a", "zz")])


def test_folds_partition_pool_and_keep_groups_whole():
    ids = [f"{i:04d}" for i in range(200)]
    bins = {i: BINS[k % 3] for k, i in enumerate(ids)}
    groups = {i: ids[(k // 3) * 3] for k, i in enumerate(ids)}  # groups of three consecutive ids
    folds = make_folds(ids, bins, groups, 5, 20261107)
    assert len(folds) == 5 and sorted(i for f in folds for i in f) == ids
    where = {i: k for k, f in enumerate(folds) for i in f}
    assert all(where[i] == where[groups[i]] for i in ids)
    for f in folds:
        shares = Counter(bins[i] for i in f)
        assert all(abs(shares[b] / len(f) - 1 / 3) < 0.05 for b in BINS)
    assert folds == make_folds(ids, bins, groups, 5, 20261107)


@pytest.fixture
def good_manifest():
    pool = [f"p{i:03d}" for i in range(60)]
    test = [f"t{i:03d}" for i in range(10)]
    bins = {i: BINS[k % 3] for k, i in enumerate(pool)}
    links = [(pool[0], pool[1]), (pool[1], pool[2]), (pool[30], pool[31])]
    groups = groups_from_links(pool, links)
    folds = make_folds(pool, bins, groups, 5, 7)
    multi = {}
    for i, g in groups.items():
        multi.setdefault(g, []).append(i)
    return Manifest(
        version=1,
        created="2026-11-07T00:00:00Z",
        git_commit="0" * 40,
        params={"pool_seed": 7},
        annotations_sha256="a" * 64,
        test=tuple(test),
        pool=tuple(pool),
        dropped_test_duplicates={"p999": "t000"},
        groups={g: tuple(sorted(m)) for g, m in multi.items() if len(m) > 1},
        folds=tuple(tuple(f) for f in folds),
        counts={"pool": len(pool)},
        sha256={i: "b" * 64 for i in pool + test},
    )


def test_valid_manifest_passes(good_manifest):
    validate_manifest(good_manifest, [("p000", "p001")])


def break_manifest(m: Manifest, fault: str):
    """``(broken manifest, links, an id the error message must name)``."""
    f0, f1 = list(m.folds[0]), list(m.folds[1])
    if fault == "test_in_pool":
        return dataclasses.replace(m, test=(*m.test, f0[0])), None, f0[0]
    if fault == "id_missing_from_folds":
        return dataclasses.replace(m, folds=(tuple(f0[1:]), *m.folds[1:])), None, f0[0]
    if fault == "id_in_two_folds":
        return dataclasses.replace(m, folds=(m.folds[0], (*f1, f0[0]), *m.folds[2:])), None, f0[0]
    if fault == "group_spans_folds":
        a, b = sorted([f0[0], f1[0]])
        return dataclasses.replace(m, groups={**m.groups, a: (a, b)}), None, a
    if fault == "group_touches_test":
        return dataclasses.replace(m, groups={**m.groups, f0[0]: (f0[0], m.test[0])}), None, m.test[0]
    if fault == "dropped_still_in_pool":
        return dataclasses.replace(m, dropped_test_duplicates={f0[0]: m.test[0]}), None, f0[0]
    if fault == "missing_sha256":
        return dataclasses.replace(m, sha256={k: v for k, v in m.sha256.items() if k != m.test[0]}), None, m.test[0]
    if fault == "link_across_folds":
        return m, [(f0[0], f1[0])], f0[0]
    if fault == "link_pool_test":
        return m, [(f0[0], m.test[0])], f0[0]
    raise AssertionError(fault)


@pytest.mark.parametrize(
    "fault",
    [
        "test_in_pool",
        "id_missing_from_folds",
        "id_in_two_folds",
        "group_spans_folds",
        "group_touches_test",
        "dropped_still_in_pool",
        "missing_sha256",
        "link_across_folds",
        "link_pool_test",
    ],
)
def test_validate_refuses(fault, good_manifest):
    bad, links, offending_id = break_manifest(good_manifest, fault)
    with pytest.raises(ManifestError, match=offending_id):
        validate_manifest(bad, links)


def test_write_load_round_trip_and_hash(tmp_path, good_manifest):
    write_manifest(tmp_path / "m.json", good_manifest)
    m, sha = load_manifest(tmp_path / "m.json")
    assert m == good_manifest and sha == sha256_file(tmp_path / "m.json")
    assert (tmp_path / "m.json").read_text().endswith("\n")
    train, val = m.fold_ids(0)
    assert set(train).isdisjoint(val) and set(train) | set(val) == set(m.pool) and val == sorted(m.folds[0])


def test_load_refuses_a_tampered_file(tmp_path, good_manifest):
    write_manifest(tmp_path / "m.json", good_manifest)
    doc = json.loads((tmp_path / "m.json").read_text())
    doc["test"].append(doc["pool"][0])
    (tmp_path / "m.json").write_text(json.dumps(doc))
    with pytest.raises(ManifestError, match=doc["pool"][0]):
        load_manifest(tmp_path / "m.json")


def test_group_of(good_manifest):
    assert good_manifest.group_of("p002") == "p000" and good_manifest.group_of("p050") == "p050"
    with pytest.raises(ManifestError, match="fold 5"):
        good_manifest.fold_ids(5)
