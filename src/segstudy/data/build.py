"""Build the COCO person manifest end to end (spec §5.2–§5.6): the ``manifest`` stage's work.

1. Fetch the 2017 annotations and index both splits.
2. Compute every ``train2017`` image's person-area fraction, bin it, and draw the seeded, stratified pool.
3. Download the pool and all of ``val2017`` (the test set), hashing every file.
4. Compute each image's perceptual hash and encoder features (images resized to 256×256 with area averaging).
5. Link pool and test images by the three rules of :mod:`segstudy.data.similarity`: pHash, features (D08) and
   Flickr upload order (D35). Drop every pool image connected to a test image, directly or through other pool
   images (D36); the links among the remaining pool images make the groups.
6. Cut the grouped, stratified folds; assemble, validate (with the links) and audit the manifest.

The encoder is the training config's: the ImageNet ResNet18 in the study (``model.pretrained = true``); tests
use a random encoder with a stricter cosine threshold.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from segstudy.config import MachinePaths
from segstudy.data.audit import Pair, audit
from segstudy.data.coco import ANNOTATIONS_URL, CocoIndex, download_images, fetch_annotations, load_rgb, person_label
from segstudy.data.manifest import (
    BINS,
    Manifest,
    dropped_for_test,
    groups_from_links,
    make_folds,
    person_bins,
    sample_pool,
    validate_manifest,
)
from segstudy.data.similarity import cosine_links, flickr_links, phash, phash_links
from segstudy.model import encoder_features

FEATURE_SIDE = 256


def _fraction(index: CocoIndex, image_id: str) -> float:
    if not index.person_annotations(image_id):
        return 0.0
    return float((person_label(index, image_id) == 1).mean())


def _bin(f: float, m: float) -> str:
    return "none" if f == 0 else "small" if f < m else "large"


def _signals(
    ids: Sequence[str], index_of: dict[str, CocoIndex], paths: MachinePaths, encoder_variables: dict, chunk: int = 256
) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    hashes: dict[str, int] = {}
    feats: dict[str, np.ndarray] = {}
    for s in range(0, len(ids), chunk):
        part = ids[s : s + chunk]
        small = []
        for image_id in part:
            im = index_of[image_id].images[image_id]
            rgb = load_rgb(paths.images_dir / im.split / im.file_name)
            hashes[image_id] = phash(rgb)
            small.append(np.asarray(Image.fromarray(rgb).resize((FEATURE_SIDE, FEATURE_SIDE), Image.Resampling.BOX)))
        for image_id, f in zip(part, encoder_features(encoder_variables, np.stack(small)), strict=True):
            feats[image_id] = f
    return hashes, feats


def _id_pairs(pairs: np.ndarray, a: Sequence[str], b: Sequence[str]) -> list[tuple[str, str]]:
    return [(a[i], b[j]) for i, j in pairs.tolist()]


def build_coco_manifest(
    cfg: dict, paths: MachinePaths, git_commit: str, encoder_variables: dict, annotations_url: str = ANNOTATIONS_URL
) -> tuple[Manifest, dict[str, Any], list[Pair]]:
    """``(manifest, audit summary, closest pairs)``; see the module docstring for the steps."""
    d = cfg["data"]
    folder, annotations_sha = fetch_annotations(paths.annotations_dir, annotations_url)
    train = CocoIndex.from_json(folder / "instances_train2017.json", "train2017")
    val = CocoIndex.from_json(folder / "instances_val2017.json", "val2017")

    fractions = {i: _fraction(train, i) for i in sorted(train.images)}
    bins, m = person_bins(fractions)
    candidates = sample_pool(bins, d["pool_size"], d["pool_seed"])
    test = sorted(val.images)
    index_of = {**{i: train for i in candidates}, **{i: val for i in test}}
    shas = download_images([index_of[i].images[i] for i in [*candidates, *test]], paths.images_dir)
    hashes, feats = _signals([*candidates, *test], index_of, paths, encoder_variables)
    flickr = {i: index_of[i].images[i].flickr_id for i in [*candidates, *test]}
    uploaded_together = {"max_gap": d["flickr_max_id_gap"], "min_cosine": d["flickr_min_cosine"]}

    def stack(ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array([hashes[i] for i in ids], np.uint64),
            np.stack([feats[i] for i in ids]),
            np.array([-1 if flickr[i] is None else flickr[i] for i in ids], np.int64),
        )

    (hp, fp, up), (ht, ft, ut) = stack(candidates), stack(test)
    pool_test = _id_pairs(phash_links(hp, ht, d["phash_max_distance"]), candidates, test)
    pool_test += _id_pairs(cosine_links(fp, ft, d["feature_min_cosine"]), candidates, test)
    pool_test += _id_pairs(flickr_links(up, fp, ut, ft, **uploaded_together), candidates, test)
    links = _id_pairs(phash_links(hp, None, d["phash_max_distance"]), candidates, candidates)
    links += _id_pairs(cosine_links(fp, None, d["feature_min_cosine"]), candidates, candidates)
    links += _id_pairs(flickr_links(up, fp, None, None, **uploaded_together), candidates, candidates)
    dropped = dropped_for_test(candidates, test, [*pool_test, *links])
    pool = [i for i in candidates if i not in dropped]
    kept = set(pool)
    links = [(a, b) for a, b in links if a in kept and b in kept]
    groups = groups_from_links(pool, links)
    folds = make_folds(pool, bins, groups, d["n_folds"], d["pool_seed"])
    members: dict[str, list[str]] = {}
    for i, g in groups.items():
        members.setdefault(g, []).append(i)

    test_bins = Counter(_bin(_fraction(val, i), m) for i in test)
    counts = {
        "train2017_images": len(train.images),
        "train2017_bins": {b: sum(1 for v in bins.values() if v == b) for b in BINS},
        "pool_before_drop": len(candidates),
        "dropped_test_duplicates": len(dropped),
        "dropped_through_chain": len(set(dropped) - {p for p, _ in pool_test}),  # no direct link to test (D36)
        "pool": len(pool),
        "test": len(test),
        "test_bins": {b: test_bins.get(b, 0) for b in BINS},
        "groups": sum(1 for v in members.values() if len(v) > 1),
        "per_fold": [{b: sum(1 for i in f if bins[i] == b) for b in BINS} for f in folds],
    }
    manifest = Manifest(
        version=1,
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        git_commit=git_commit,
        params={
            k: d[k]
            for k in (
                "pool_size",
                "pool_seed",
                "n_folds",
                "phash_max_distance",
                "feature_min_cosine",
                "flickr_max_id_gap",
                "flickr_min_cosine",
            )
        }
        | {"median_person_fraction": m, "feature_side": FEATURE_SIDE, "encoder_pretrained": cfg["model"]["pretrained"]},
        annotations_sha256=annotations_sha,
        test=tuple(test),
        pool=tuple(pool),
        dropped_test_duplicates=dropped,
        groups={g: tuple(sorted(v)) for g, v in members.items() if len(v) > 1},
        folds=tuple(tuple(f) for f in folds),
        counts=counts,
        sha256={i: shas[i] for i in (*pool, *test)},
    )
    validate_manifest(manifest, [*links, *[(p, t) for p, t in pool_test if p in kept]])
    summary, pairs = audit(
        manifest,
        hashes,
        feats,
        phash_max_distance=d["phash_max_distance"],
        feature_min_cosine=d["feature_min_cosine"],
        flickr=flickr,
        flickr_max_id_gap=d["flickr_max_id_gap"],
        flickr_min_cosine=d["flickr_min_cosine"],
    )
    return manifest, summary, pairs
