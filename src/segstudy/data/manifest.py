"""The split manifest: which images are test, which form the pool, and how the pool is cut into folds.

**Three disjoint sets in every run** (spec §5.2; D05–D07). *Test* is all of COCO ``val2017`` and is touched
only by the final evaluation. The *pool* is a seeded, stratified sample of ``train2017``; it is cut into
``n_folds`` folds, and run *k* validates on fold *k* and trains on the others.

**Stratification** (D06). An image's *person-area fraction* f is the share of its pixels covered by non-crowd
person masks. With m the median of f over images that have a person: ``none`` (f = 0), ``small``
(0 < f < m), ``large`` (f ≥ m). The pool takes each bin in proportion to its share of the candidates
(largest-remainder rounding), and the folds keep those shares.

**Groups** (D08). Near-duplicate images (see :mod:`segstudy.data.similarity`) are linked; the connected
components of the links are *groups*, and a group always lands in one fold. Pool images linked to a test
image are dropped from the pool; test is never changed.

**The guard.** :func:`load_manifest` is the only way the rest of the code obtains image ids, and it always
runs :func:`validate_manifest`, which raises :class:`ManifestError` naming the offending ids if any
separation rule is broken (spec §5.5, rows 1–2).

The manifest file is committed to git and never rewritten in place: a change is a new version (spec §5.4).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from segstudy.hashing import sha256_file

BINS = ("none", "small", "large")


class ManifestError(Exception):
    """The manifest breaks a data-separation rule; the message names the ids."""


def _names(ids: Iterable[str], limit: int = 10) -> str:
    ids = sorted(ids)
    more = f" and {len(ids) - limit} more" if len(ids) > limit else ""
    return ", ".join(ids[:limit]) + more


# ----------------------------------------------------------------------------------------------- building


def person_bins(fractions: Mapping[str, float]) -> tuple[dict[str, str], float]:
    """``(bin per id, m)``: ``none`` if f = 0, ``small`` if 0 < f < m, ``large`` if f ≥ m (m = median of f > 0)."""
    positive = [f for f in fractions.values() if f > 0]
    m = float(np.median(positive)) if positive else 0.0
    bins = {i: "none" if f == 0 else "small" if f < m else "large" for i, f in fractions.items()}
    return bins, m


def sample_pool(bins: Mapping[str, str], n: int, seed: int) -> list[str]:
    """``n`` ids without replacement, each bin in proportion to its share (largest remainder), sorted."""
    if n > len(bins):
        raise ManifestError(f"pool of {n} requested from {len(bins)} candidates")
    by_bin = {b: sorted(i for i, v in bins.items() if v == b) for b in BINS}
    exact = {b: n * len(by_bin[b]) / len(bins) for b in BINS}
    quota = {b: int(exact[b]) for b in BINS}
    short = n - sum(quota.values())
    for b in sorted(BINS, key=lambda b: (-(exact[b] - quota[b]), BINS.index(b)))[:short]:
        quota[b] += 1
    rng = np.random.Generator(np.random.PCG64(seed))
    chosen: list[str] = []
    for b in BINS:
        if quota[b]:
            chosen += [str(x) for x in rng.choice(by_bin[b], size=quota[b], replace=False)]
    return sorted(chosen)


def groups_from_links(ids: Sequence[str], links: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Every id's group: the connected components of ``links``, each named by its smallest member."""
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        unknown = [x for x in (a, b) if x not in parent]
        if unknown:
            raise ManifestError(f"link between unknown ids: {_names(unknown)}")
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def dropped_for_test(pool: Sequence[str], test: Sequence[str], links: Iterable[tuple[str, str]]) -> dict[str, str]:
    """The pool images to drop, each mapped to a test image it is connected to (D36).

    Connected means through any chain of links, over pool and test together: a burst of three photos with
    one in test drops the other two, even when only one of them is linked to the test photo directly.
    Each dropped image names the smallest test id of its component."""
    groups = groups_from_links([*pool, *test], links)
    test_of: dict[str, str] = {}
    for t in sorted(test):
        test_of.setdefault(groups[t], t)
    return {p: test_of[groups[p]] for p in pool if groups[p] in test_of}


def make_folds(
    ids: Sequence[str], bins: Mapping[str, str], groups: Mapping[str, str], n_folds: int, seed: int
) -> list[list[str]]:
    """``n_folds`` sorted id lists: scikit-learn's StratifiedGroupKFold on the sorted ids (strata = bins)."""
    ordered = sorted(ids)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    y = [bins[i] for i in ordered]
    g = [groups[i] for i in ordered]
    return [sorted(ordered[k] for k in held_out) for _, held_out in splitter.split(np.zeros(len(ordered)), y, g)]


# ----------------------------------------------------------------------------------------------- the manifest


@dataclass(frozen=True)
class Manifest:
    """The committed split: test ids, the pool, its groups and folds, and every image's SHA-256."""

    version: int
    created: str
    git_commit: str
    params: dict[str, Any]
    annotations_sha256: str
    test: tuple[str, ...]
    pool: tuple[str, ...]
    dropped_test_duplicates: dict[str, str]
    groups: dict[str, tuple[str, ...]]
    folds: tuple[tuple[str, ...], ...]
    counts: dict[str, Any]
    sha256: dict[str, str] = field(repr=False)

    @cached_property
    def _group_lookup(self) -> dict[str, str]:
        return {member: gid for gid, members in self.groups.items() for member in members}

    def group_of(self, image_id: str) -> str:
        """The id's group; an image in no multi-member group is its own group."""
        return self._group_lookup.get(image_id, image_id)

    def fold_ids(self, k: int) -> tuple[list[str], list[str]]:
        """``(train ids, validation ids)`` of run *k*: validation is fold *k*, train the other folds."""
        if not 0 <= k < len(self.folds):
            raise ManifestError(f"fold {k} does not exist ({len(self.folds)} folds)")
        train = sorted(i for j, f in enumerate(self.folds) if j != k for i in f)
        return train, sorted(self.folds[k])


def validate_manifest(m: Manifest, links: Iterable[tuple[str, str]] | None = None) -> None:
    """Raise :class:`ManifestError` naming the ids if any separation rule is broken (spec §5.5 rows 1–2)."""
    test, pool = set(m.test), set(m.pool)
    if len(test) != len(m.test) or len(pool) != len(m.pool):
        dup = [i for i, c in {**_count(m.test), **_count(m.pool)}.items() if c > 1]
        raise ManifestError(f"ids listed twice in test or pool: {_names(dup)}")
    if test & pool:
        raise ManifestError(f"ids in both test and pool: {_names(test & pool)}")
    fold_of: dict[str, int] = {}
    twice: set[str] = set()
    for k, fold in enumerate(m.folds):
        for i in fold:
            if i in fold_of:
                twice.add(i)
            fold_of[i] = k
    if twice:
        raise ManifestError(f"ids in more than one fold: {_names(twice)}")
    if set(fold_of) != pool:
        missing, extra = pool - set(fold_of), set(fold_of) - pool
        raise ManifestError(f"folds do not partition the pool: missing {_names(missing)}; not in pool {_names(extra)}")
    for gid, members in m.groups.items():
        in_test = [i for i in members if i in test]
        if in_test:
            raise ManifestError(f"group {gid} has members in test: {_names(in_test)}")
        outside = [i for i in members if i not in pool]
        if outside:
            raise ManifestError(f"group {gid} has members outside the pool: {_names(outside)}")
        folds = {fold_of[i] for i in members}
        if len(folds) > 1:
            raise ManifestError(f"group {gid} spans folds {sorted(folds)}: {_names(members)}")
    still = [i for i in m.dropped_test_duplicates if i in pool]
    if still:
        raise ManifestError(f"dropped test duplicates still in the pool: {_names(still)}")
    no_hash = [i for i in (*m.test, *m.pool) if i not in m.sha256]
    if no_hash:
        raise ManifestError(f"ids without a sha256: {_names(no_hash)}")
    for a, b in links or ():
        if a in pool and b in pool and fold_of[a] != fold_of[b]:
            raise ManifestError(f"near-duplicates {a} and {b} are in folds {fold_of[a]} and {fold_of[b]}")
        if (a in pool and b in test) or (a in test and b in pool):
            p, t = (a, b) if a in pool else (b, a)
            raise ManifestError(f"pool image {p} is a near-duplicate of test image {t}")


def _count(ids: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in ids:
        out[i] = out.get(i, 0) + 1
    return out


def write_manifest(path: Path, m: Manifest) -> None:
    """Write ``m`` as sorted, indented JSON with a trailing newline (atomically)."""
    path = Path(path)
    doc = asdict(m)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def load_manifest(path: Path) -> tuple[Manifest, str]:
    """``(manifest, file SHA-256)``, validated. The only way the study reads image ids."""
    path = Path(path)
    doc = json.loads(path.read_text())
    m = Manifest(
        version=doc["version"],
        created=doc["created"],
        git_commit=doc["git_commit"],
        params=doc["params"],
        annotations_sha256=doc["annotations_sha256"],
        test=tuple(doc["test"]),
        pool=tuple(doc["pool"]),
        dropped_test_duplicates=dict(doc["dropped_test_duplicates"]),
        groups={g: tuple(members) for g, members in doc["groups"].items()},
        folds=tuple(tuple(f) for f in doc["folds"]),
        counts=doc["counts"],
        sha256=dict(doc["sha256"]),
    )
    validate_manifest(m)
    return m, sha256_file(path)
