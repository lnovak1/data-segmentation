"""The leakage audit: evidence that no near-copy crosses from train to validation, or from pool to test.

Run once, after the manifest is built and before ``protocol-v1`` (spec §5.6, D08). For every validation image
of every fold it finds the most similar train image *of that run* (highest encoder-feature cosine, and
separately the smallest pHash distance); for every test image, the most similar pool image. It reports:

* ``groups``: how many near-duplicate groups there are and how large;
* ``per_fold[k]`` and ``test_vs_pool``: the distribution of those nearest similarities — cosine quantiles
  0.5 / 0.9 / 0.99 / max and pHash-distance quantiles 0.5 / 0.1 / 0.01 / min (both read "how close is the
  closest pair");
* ``violations``: every nearest pair at or above either threshold, and every pair across a split that the
  Flickr rule links (uploaded together and alike; D35). It must be empty: grouping puts linked images in one
  fold and drops pool images linked to test, so a violation means the manifest is wrong.
* ``flickr_links``: how many pool pairs the Flickr rule grouped and how many pool/test pairs it dropped.

The HTML page (:func:`write_audit_page`) shows the closest surviving pairs side by side for a human to
confirm that none is the same scene, then the Flickr links with the lowest cosine, to show what the rule
catches at its weakest. Every row gives the two photos' Flickr id gap. It uses images only, never labels or
model outputs, so looking at test images here biases no training choice.
"""

from __future__ import annotations

import base64
import html
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from segstudy.data.manifest import Manifest
from segstudy.data.similarity import flickr_links


@dataclass(frozen=True)
class Pair:
    """A reference image ``a`` (train or pool) and its nearest query image ``b`` (validation or test)."""

    a: str
    b: str
    relation: str
    hamming: int
    cosine: float
    flickr_gap: int | None = None


@dataclass(frozen=True)
class _Nearest:
    query: list[str]
    by_cosine: list[str]
    cosine: np.ndarray
    cosine_pair_hamming: np.ndarray
    by_hamming: list[str]
    hamming: np.ndarray
    hamming_pair_cosine: np.ndarray


def _nearest(
    query: Sequence[str],
    ref: Sequence[str],
    phashes: Mapping[str, int],
    feats: Mapping[str, np.ndarray],
    chunk: int = 1024,
) -> _Nearest:
    fq = np.stack([feats[i] for i in query]).astype(np.float32)
    fr = np.stack([feats[i] for i in ref]).astype(np.float32)
    hq = np.array([phashes[i] for i in query], np.uint64)
    hr = np.array([phashes[i] for i in ref], np.uint64)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("ic", "c", "ch", "ih", "h", "hc")}
    for s in range(0, len(query), chunk):
        sims = fq[s : s + chunk] @ fr.T
        dist = np.bitwise_count(hq[s : s + chunk, None] ^ hr[None, :]).astype(np.int64)
        rows = np.arange(len(sims))
        ic, ih = sims.argmax(axis=1), dist.argmin(axis=1)
        parts["ic"].append(ic)
        parts["c"].append(sims[rows, ic])
        parts["ch"].append(dist[rows, ic])
        parts["ih"].append(ih)
        parts["h"].append(dist[rows, ih])
        parts["hc"].append(sims[rows, ih])
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    return _Nearest(
        list(query), [ref[i] for i in cat["ic"]], cat["c"], cat["ch"], [ref[i] for i in cat["ih"]], cat["h"], cat["hc"]
    )


def _stats(n: _Nearest) -> dict[str, float]:
    c, h = n.cosine, n.hamming
    return {
        "n": len(c),
        "cosine_q50": float(np.quantile(c, 0.5)),
        "cosine_q90": float(np.quantile(c, 0.9)),
        "cosine_q99": float(np.quantile(c, 0.99)),
        "cosine_max": float(c.max()),
        "hamming_q50": float(np.quantile(h, 0.5)),
        "hamming_q10": float(np.quantile(h, 0.1)),
        "hamming_q01": float(np.quantile(h, 0.01)),
        "hamming_min": float(h.min()),
    }


def _violations(n: _Nearest, relation: str, max_distance: int, min_cosine: float) -> list[Pair]:
    out = []
    for k, q in enumerate(n.query):
        if n.cosine[k] >= min_cosine:
            out.append(Pair(n.by_cosine[k], q, relation, int(n.cosine_pair_hamming[k]), float(n.cosine[k])))
        if n.hamming[k] <= max_distance:
            out.append(Pair(n.by_hamming[k], q, relation, int(n.hamming[k]), float(n.hamming_pair_cosine[k])))
    return out


def _top(n: _Nearest, relation: str, top: int) -> list[Pair]:
    pairs = [
        Pair(n.by_cosine[k], q, relation, int(n.cosine_pair_hamming[k]), float(n.cosine[k]))
        for k, q in enumerate(n.query)
    ]
    return sorted(pairs, key=lambda p: (-p.cosine, p.hamming, p.a, p.b))[:top]


def _flickr_pairs(
    ref: Sequence[str],
    query: Sequence[str] | None,
    relation: str,
    phashes: Mapping[str, int],
    feats: Mapping[str, np.ndarray],
    flickr: Mapping[str, int | None],
    max_gap: int,
    min_cosine: float,
) -> list[Pair]:
    """The pairs the Flickr rule links: each ``ref`` image (train or pool) with a ``query`` image (validation
    or test), or, with ``query=None``, two ``ref`` images."""

    def ids(xs: Sequence[str]) -> np.ndarray:
        return np.array([-1 if flickr.get(i) is None else flickr[i] for i in xs], np.int64)

    def f(xs: Sequence[str]) -> np.ndarray:
        return np.stack([feats[i] for i in xs]).astype(np.float32)

    if not ref or (query is not None and not query):
        return []
    rule = partial(flickr_links, max_gap=max_gap, min_cosine=min_cosine)
    if query is None:
        found = [(ref[i], ref[j]) for i, j in rule(ids(ref), f(ref), None, None).tolist()]
    else:
        found = [(ref[j], query[i]) for i, j in rule(ids(query), f(query), ids(ref), f(ref)).tolist()]
    return [Pair(a, b, relation, (phashes[a] ^ phashes[b]).bit_count(), float(feats[a] @ feats[b])) for a, b in found]


def _with_gap(pairs: list[Pair], flickr: Mapping[str, int | None] | None) -> list[Pair]:
    def gap(p: Pair) -> int | None:
        fa, fb = (None, None) if flickr is None else (flickr.get(p.a), flickr.get(p.b))
        return None if fa is None or fb is None else abs(fa - fb)

    return [replace(p, flickr_gap=gap(p)) for p in pairs]


def audit(
    m: Manifest,
    phashes: Mapping[str, int],
    feats: Mapping[str, np.ndarray],
    top: int = 50,
    *,
    phash_max_distance: int = 8,
    feature_min_cosine: float = 0.95,
    flickr: Mapping[str, int | None] | None = None,
    flickr_max_id_gap: int = 2_000_000,
    flickr_min_cosine: float = 0.85,
) -> tuple[dict[str, Any], list[Pair]]:
    """``(summary, pairs for the page)``: the ``top`` closest train/validation pairs (over all folds), the ``top``
    closest pool/test pairs, then (with ``flickr``, image id → Flickr photo id) the ``top`` Flickr-linked pool
    pairs and dropped pool/test pairs with the lowest cosine. See the module docstring for the summary."""
    sizes = Counter(len(members) for members in m.groups.values())
    largest = sorted(((gid, len(members)) for gid, members in m.groups.items()), key=lambda t: (-t[1], t[0]))[:10]
    thresholds: dict[str, Any] = {"phash_max_distance": phash_max_distance, "feature_min_cosine": feature_min_cosine}
    if flickr is not None:
        thresholds |= {"flickr_max_id_gap": flickr_max_id_gap, "flickr_min_cosine": flickr_min_cosine}
    summary: dict[str, Any] = {
        "groups": {"count": len(m.groups), "sizes": dict(sorted(sizes.items())), "largest": largest},
        "per_fold": {},
        "thresholds": thresholds,
    }

    def uploaded_together(ref: Sequence[str], query: Sequence[str] | None, relation: str) -> list[Pair]:
        if flickr is None:
            return []
        return _flickr_pairs(ref, query, relation, phashes, feats, flickr, flickr_max_id_gap, flickr_min_cosine)

    violations: list[Pair] = []
    cross: list[Pair] = []
    for k in range(len(m.folds)):
        train, val = m.fold_ids(k)
        n = _nearest(val, train, phashes, feats)
        relation = f"train/val fold {k}"
        summary["per_fold"][k] = _stats(n)
        violations += _violations(n, relation, phash_max_distance, feature_min_cosine)
        violations += uploaded_together(train, val, relation)
        cross += _top(n, relation, top)
    n = _nearest(list(m.test), list(m.pool), phashes, feats)
    summary["test_vs_pool"] = _stats(n)
    violations += _violations(n, "pool/test", phash_max_distance, feature_min_cosine)
    violations += uploaded_together(list(m.pool), list(m.test), "pool/test")
    unique = {(v.a, v.b): v for v in violations}
    summary["violations"] = [asdict(v) for v in _with_gap(list(unique.values()), flickr)]
    closest = sorted(cross, key=lambda p: (-p.cosine, p.hamming, p.a, p.b))[:top] + _top(n, "pool/test", top)
    if flickr is not None:
        grouped = uploaded_together(list(m.pool), None, "flickr link: pool")
        dropped = uploaded_together(sorted(m.dropped_test_duplicates), list(m.test), "flickr link: pool/test (dropped)")
        summary["flickr_links"] = {"pool": len(grouped), "dropped_pool_test": len(dropped)}
        for linked in (grouped, dropped):
            closest += sorted(linked, key=lambda p: (p.cosine, p.a, p.b))[:top]
    return summary, _with_gap(closest, flickr)


def write_audit_page(path: Path, pairs: Sequence[Pair], thumbnail: Callable[[str], bytes]) -> None:
    """One self-contained HTML file: each pair's two thumbnails (base64 JPEG) with ids and scores."""

    def img(image_id: str) -> str:
        data = base64.b64encode(thumbnail(image_id)).decode("ascii")
        return f'<img alt="{html.escape(image_id)}" src="data:image/jpeg;base64,{data}">'

    rows = "\n".join(
        f"<tr><td>{html.escape(p.relation)}</td><td>{p.cosine:.4f}</td><td>{p.hamming}</td>"
        f"<td>{'—' if p.flickr_gap is None else f'{p.flickr_gap:,}'}</td>"
        f"<td>{img(p.a)}<br>{html.escape(p.a)}</td><td>{img(p.b)}<br>{html.escape(p.b)}</td></tr>"
        for p in pairs
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Leakage audit</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px}}td{{padding:6px;vertical-align:top;
text-align:center}}img{{max-width:256px;max-height:256px}}tr:nth-child(even){{background:#f3f3f3}}</style>
</head><body>
<h1>Leakage audit: closest pairs</h1>
<p>Rows <b>train/val</b> and <b>pool/test</b>: a reference image (train or pool, left) and the most similar
validation or test image (right). None of them should be the same scene or the same shoot. If one is, tighten
the rules and rebuild the manifest.</p>
<p>Rows <b>flickr link</b>: pairs the "uploaded together" rule linked (kept in one fold, or the pool image
dropped), lowest cosine first. They show what the rule catches at its weakest; linking a look-alike costs a
little data, missing a shoot leaks it.</p>
<table><tr><th>relation</th><th>cosine</th><th>pHash distance</th><th>Flickr id gap</th><th>train / pool</th>
<th>validation / test</th></tr>
{rows}
</table></body></html>
"""
    Path(path).write_text(page)
