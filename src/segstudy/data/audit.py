"""The leakage audit: evidence that no near-copy crosses from train to validation, or from pool to test.

Run once, after the manifest is built and before ``protocol-v1`` (spec §5.6, D08). For every validation image
of every fold it finds the most similar train image *of that run* (highest encoder-feature cosine, and
separately the smallest pHash distance); for every test image, the most similar pool image. It reports:

* ``groups``: how many near-duplicate groups there are and how large;
* ``per_fold[k]`` and ``test_vs_pool``: the distribution of those nearest similarities — cosine quantiles
  0.5 / 0.9 / 0.99 / max and pHash-distance quantiles 0.5 / 0.1 / 0.01 / min (both read "how close is the
  closest pair");
* ``violations``: every nearest pair at or above either threshold. It must be empty: grouping puts linked
  images in one fold and drops pool images linked to test, so a violation means the manifest is wrong.

The HTML page (:func:`write_audit_page`) shows the closest surviving pairs side by side for a human to
confirm that none is the same scene. It uses images only, never labels or model outputs, so looking at
test images here biases no training choice.
"""

from __future__ import annotations

import base64
import html
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from segstudy.data.manifest import Manifest


@dataclass(frozen=True)
class Pair:
    """A reference image ``a`` (train or pool) and its nearest query image ``b`` (validation or test)."""

    a: str
    b: str
    relation: str
    hamming: int
    cosine: float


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


def audit(
    m: Manifest,
    phashes: Mapping[str, int],
    feats: Mapping[str, np.ndarray],
    top: int = 50,
    *,
    phash_max_distance: int = 8,
    feature_min_cosine: float = 0.95,
) -> tuple[dict[str, Any], list[Pair]]:
    """``(summary, closest pairs)``: the ``top`` closest train/validation pairs (over all folds) and the
    ``top`` closest pool/test pairs. See the module docstring for the summary's contents."""
    sizes = Counter(len(members) for members in m.groups.values())
    largest = sorted(((gid, len(members)) for gid, members in m.groups.items()), key=lambda t: (-t[1], t[0]))[:10]
    summary: dict[str, Any] = {
        "groups": {"count": len(m.groups), "sizes": dict(sorted(sizes.items())), "largest": largest},
        "per_fold": {},
        "thresholds": {"phash_max_distance": phash_max_distance, "feature_min_cosine": feature_min_cosine},
    }
    violations: list[Pair] = []
    cross: list[Pair] = []
    for k in range(len(m.folds)):
        train, val = m.fold_ids(k)
        n = _nearest(val, train, phashes, feats)
        relation = f"train/val fold {k}"
        summary["per_fold"][k] = _stats(n)
        violations += _violations(n, relation, phash_max_distance, feature_min_cosine)
        cross += _top(n, relation, top)
    n = _nearest(list(m.test), list(m.pool), phashes, feats)
    summary["test_vs_pool"] = _stats(n)
    violations += _violations(n, "pool/test", phash_max_distance, feature_min_cosine)
    unique = {(v.a, v.b): v for v in violations}
    summary["violations"] = [asdict(v) for v in unique.values()]
    closest = sorted(cross, key=lambda p: (-p.cosine, p.hamming, p.a, p.b))[:top] + _top(n, "pool/test", top)
    return summary, closest


def write_audit_page(path: Path, pairs: Sequence[Pair], thumbnail: Callable[[str], bytes]) -> None:
    """One self-contained HTML file: each pair's two thumbnails (base64 JPEG) with ids and scores."""

    def img(image_id: str) -> str:
        data = base64.b64encode(thumbnail(image_id)).decode("ascii")
        return f'<img alt="{html.escape(image_id)}" src="data:image/jpeg;base64,{data}">'

    rows = "\n".join(
        f"<tr><td>{html.escape(p.relation)}</td><td>{p.cosine:.4f}</td><td>{p.hamming}</td>"
        f"<td>{img(p.a)}<br>{html.escape(p.a)}</td><td>{img(p.b)}<br>{html.escape(p.b)}</td></tr>"
        for p in pairs
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Leakage audit</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px}}td{{padding:6px;vertical-align:top;
text-align:center}}img{{max-width:256px;max-height:256px}}tr:nth-child(even){{background:#f3f3f3}}</style>
</head><body>
<h1>Leakage audit: closest pairs</h1>
<p>Each row is a reference image (train or pool, left) and the most similar validation or test image (right).
None of them should be the same scene. If one is, tighten the thresholds and rebuild the manifest.</p>
<table><tr><th>relation</th><th>cosine</th><th>pHash distance</th><th>train / pool</th>
<th>validation / test</th></tr>
{rows}
</table></body></html>
"""
    Path(path).write_text(page)
