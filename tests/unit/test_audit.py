"""Leakage audit numbers and the review page (spec §5.6, D08)."""

import dataclasses

import numpy as np
import pytest

from segstudy.data.audit import Pair, audit, write_audit_page
from segstudy.data.manifest import BINS, Manifest, groups_from_links, make_folds


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture
def manifest_with_feats():
    rng = np.random.default_rng(0)
    pool = [f"p{i:03d}" for i in range(50)]
    test = [f"t{i:03d}" for i in range(8)]
    bins = {i: BINS[k % 3] for k, i in enumerate(pool)}
    groups = groups_from_links(pool, [(pool[0], pool[1])])
    folds = make_folds(pool, bins, groups, 5, 3)
    m = Manifest(
        version=1,
        created="x",
        git_commit="0" * 40,
        params={},
        annotations_sha256="a" * 64,
        test=tuple(test),
        pool=tuple(pool),
        dropped_test_duplicates={},
        groups={pool[0]: (pool[0], pool[1])},
        folds=tuple(tuple(f) for f in folds),
        counts={},
        sha256={i: "b" * 64 for i in pool + test},
    )
    ids = pool + test
    phashes = {i: int(h) for i, h in zip(ids, rng.integers(0, 2**63, len(ids), dtype=np.uint64), strict=True)}
    feats = dict(zip(ids, _unit(rng.normal(size=(len(ids), 64)).astype(np.float32)), strict=True))
    return m, phashes, feats


def test_audit_reports_no_violation_for_valid_manifest(manifest_with_feats):
    summary, pairs = audit(*manifest_with_feats, top=5)
    assert summary["violations"] == [] and set(summary["per_fold"]) == {0, 1, 2, 3, 4}
    assert summary["groups"]["count"] == 1 and summary["groups"]["sizes"] == {2: 1}
    assert {"cosine_q50", "cosine_max", "hamming_q50", "hamming_min"} <= set(summary["test_vs_pool"])
    tv = [p for p in pairs if p.relation.startswith("train/val")]
    pt = [p for p in pairs if p.relation == "pool/test"]
    assert len(tv) == 5 and len(pt) == 5
    assert [p.cosine for p in tv] == sorted((p.cosine for p in tv), reverse=True)


def test_audit_flags_a_planted_cross_fold_duplicate(manifest_with_feats):
    m, phashes, feats = manifest_with_feats
    val_id = m.folds[0][0]
    train_id = m.folds[1][0]  # in the train side of fold 0's run
    phashes, feats = dict(phashes), dict(feats)
    phashes[train_id], feats[train_id] = phashes[val_id], feats[val_id]
    summary, _ = audit(m, phashes, feats, top=3)
    flagged = {(v["a"], v["b"]) for v in summary["violations"]}
    assert (train_id, val_id) in flagged or (val_id, train_id) in flagged


def test_audit_flags_a_pool_image_copying_test(manifest_with_feats):
    m, phashes, feats = manifest_with_feats
    phashes = {**phashes, m.pool[5]: phashes[m.test[2]] ^ 0b111}  # 3 bits apart: a pHash link
    summary, _ = audit(m, phashes, feats, top=3)
    assert any(
        {v["a"], v["b"]} == {m.pool[5], m.test[2]} and v["relation"] == "pool/test" for v in summary["violations"]
    )


def _flickr_far_apart(m):
    return {i: 10**8 * k for k, i in enumerate([*m.pool, *m.test])}


def _alike(f_to: np.ndarray, f_from: np.ndarray) -> np.ndarray:
    """A unit vector at cosine ~0.89 from ``f_to`` (random 64-d rows are nearly orthogonal): alike, below 0.95."""
    return _unit((f_to + 0.5 * f_from)[None])[0]


def test_audit_flags_a_pool_image_uploaded_with_a_test_image(manifest_with_feats):
    m, phashes, feats = manifest_with_feats
    p, t = m.pool[5], m.test[2]
    flickr = {**_flickr_far_apart(m), p: _flickr_far_apart(m)[t] + 3}
    summary, _ = audit(m, phashes, {**feats, p: _alike(feats[t], feats[p])}, top=3, flickr=flickr)
    assert summary["thresholds"]["flickr_max_id_gap"] == 2_000_000
    assert any({v["a"], v["b"]} == {p, t} and v["relation"] == "pool/test" for v in summary["violations"])


def test_pairs_carry_the_flickr_gap_and_the_flickr_links_are_listed(manifest_with_feats):
    m, phashes, feats = manifest_with_feats
    a, b = m.groups[m.pool[0]]  # one group, so one fold: a Flickr link here is not a violation
    flickr = {**_flickr_far_apart(m), b: _flickr_far_apart(m)[a] + 7}
    summary, pairs = audit(m, phashes, {**feats, b: _alike(feats[a], feats[b])}, top=3, flickr=flickr)
    assert summary["violations"] == []
    assert all(p.flickr_gap == abs(flickr[p.a] - flickr[p.b]) for p in pairs)
    linked = [p for p in pairs if p.relation == "flickr link: pool"]
    assert [(p.a, p.b, p.flickr_gap) for p in linked] == [(a, b, 7)]


def test_audit_page_is_self_contained(tmp_path, manifest_with_feats):
    _, pairs = audit(*manifest_with_feats, top=2)
    jpeg = bytes.fromhex("ffd8ffe000104a464946")  # any bytes: the page only embeds them
    write_audit_page(tmp_path / "a.html", pairs, thumbnail=lambda image_id: jpeg)
    html = (tmp_path / "a.html").read_text()
    assert html.count("data:image/jpeg;base64,") == 2 * len(pairs) and "http" not in html
    assert all(p.a in html and p.b in html for p in pairs) and "Flickr id gap" in html


def test_pair_is_a_plain_record():
    p = Pair("x", "y", "pool/test", 3, 0.5)
    assert dataclasses.asdict(p) == {
        "a": "x",
        "b": "y",
        "relation": "pool/test",
        "hamming": 3,
        "cosine": 0.5,
        "flickr_gap": None,
    }
