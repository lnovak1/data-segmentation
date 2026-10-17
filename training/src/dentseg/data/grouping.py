"""Find X-rays that probably belong to the same patient, so no patient crosses splits.

CariesXrays has 6,000 images from 5,380 patients (Chen et al., AAAI 2024), so about 620
images are repeat visits — but the files carry **no patient ids**. If two visits of one
patient landed in train and test, the test score would be optimistic (data leakage).
We therefore *infer* patient identity in three stages, cheapest first:

1. **Propose** pairs with two complementary global similarities:

   * an ImageNet ResNet18 embedding (He et al., CVPR 2016), compared by cosine, which is
     robust to exposure changes between visits; each image's ``k`` nearest neighbours are
     proposed;
   * a perceptual hash (pHash, 64 bits), compared by Hamming distance, which catches
     near-identical images regardless of the neighbour count.

2. **Rank** the proposals by geometric verification: ORB keypoints (Rublee et al., ICCV 2011)
   matched with Lowe's ratio test and a RANSAC homography. Two panoramics of the same
   dentition share many rigidly-consistent keypoints (restorations, crowns, implants);
   different patients do not. Only the central dentition region is used, so the
   machine's printed markers and the image borders cannot create false matches.

3. **Confirm** by a human on a review sheet (:mod:`dentseg.data.review_sheet`), then build
   groups as connected components of the confirmed pairs (:func:`build_groups`).

The thesis states that patient identity is inferred, not given.
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import imagehash
import numpy as np
import torch
from PIL import Image

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_EMBED_SIZE_WH = (512, 256)  # panoramics are ~2:1; this keeps the aspect and is cheap
_ORB_WIDTH = 1024
_CROP_X = (0.15, 0.85)  # dentition region, as fractions of width/height
_CROP_Y = (0.20, 0.90)


def _auto_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resnet18_embedder(pretrained: bool = True) -> torch.nn.Module:
    """ResNet18 without its classifier (512-d global-average-pooled features), in eval mode."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = torch.nn.Identity()
    return model.eval()


def _load_for_embedding(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        gray = im.convert("L").resize(_EMBED_SIZE_WH, Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0)
    x = x.unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def compute_embeddings(paths: Sequence[Path], model: torch.nn.Module, device: str = "cpu",
                       batch_size: int = 32) -> np.ndarray:
    """Return an ``N × 512`` float32 array of L2-normalised ResNet18 embeddings."""
    model = model.to(device)
    out = []
    for start in range(0, len(paths), batch_size):
        batch = torch.stack([_load_for_embedding(p) for p in paths[start:start + batch_size]])
        feats = model(batch.to(device)).float().cpu()
        out.append(torch.nn.functional.normalize(feats, dim=1).numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 512), np.float32)


def compute_phashes(paths: Sequence[Path]) -> np.ndarray:
    """Return one 64-bit perceptual hash per image as a ``uint64`` array."""
    hashes = []
    for p in paths:
        with Image.open(p) as im:
            hashes.append(int(str(imagehash.phash(im, hash_size=8)), 16))
    return np.array(hashes, dtype=np.uint64)


def phash_pairs(hashes: np.ndarray, max_distance: int) -> list[tuple[int, int, int]]:
    """All ``(i, j, distance)`` with ``i < j`` and Hamming distance ≤ ``max_distance``.

    Vectorised with XOR + popcount, one block of rows at a time to bound memory.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    pairs: list[tuple[int, int, int]] = []
    block = 512
    for start in range(0, len(hashes), block):
        rows = hashes[start:start + block, None]
        dist = np.bitwise_count(rows ^ hashes[None, :])
        ii, jj = np.nonzero(dist <= max_distance)
        for i, j in zip(ii + start, jj):
            if i < j:
                pairs.append((int(i), int(j), int(dist[i - start, j])))
    return pairs


def knn_pairs(emb: np.ndarray, k: int) -> list[tuple[int, int, float]]:
    """Unique ``(i, j, cosine)`` pairs, ``i < j``, among each row's ``k`` nearest neighbours."""
    emb = np.asarray(emb, dtype=np.float32)
    k = min(k, len(emb) - 1)
    found: dict[tuple[int, int], float] = {}
    block = 1024
    for start in range(0, len(emb), block):
        sims = emb[start:start + block] @ emb.T
        for r in range(sims.shape[0]):
            sims[r, start + r] = -np.inf  # never pair an image with itself
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k] if k > 0 else np.zeros((len(sims), 0), int)
        for r, neighbours in enumerate(nn):
            i = start + r
            for j in neighbours:
                a, b = (i, int(j)) if i < j else (int(j), i)
                found[(a, b)] = float(sims[r, j])
    return [(a, b, c) for (a, b), c in sorted(found.items())]


def _orb_features(gray: np.ndarray, n_features: int = 2000) -> tuple[np.ndarray, np.ndarray | None]:
    """Keypoint coordinates and ORB descriptors of the resized, dentition-cropped image."""
    h, w = gray.shape
    scale = _ORB_WIDTH / w
    img = cv2.resize(gray, (_ORB_WIDTH, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    H, W = img.shape
    x0, x1 = int(_CROP_X[0] * W), int(_CROP_X[1] * W)
    y0, y1 = int(_CROP_Y[0] * H), int(_CROP_Y[1] * H)
    keypoints, desc = cv2.ORB_create(nfeatures=n_features).detectAndCompute(img[y0:y1, x0:x1], None)
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
    return pts, desc


def _inliers(fa: tuple[np.ndarray, np.ndarray | None], fb: tuple[np.ndarray, np.ndarray | None]) -> int:
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, *rest in (pair for pair in matches if len(pair) == 2) if m.distance < 0.75 * rest[0].distance]
    if len(good) < 8:
        return 0
    src = pa[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst = pb[[m.trainIdx for m in good]].reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


def orb_inliers(a: np.ndarray, b: np.ndarray, n_features: int = 2000) -> int:
    """Number of RANSAC-homography inliers among ratio-test ORB matches between two images."""
    return _inliers(_orb_features(a, n_features), _orb_features(b, n_features))


def build_candidates(data_dir: Path, k: int = 10, max_phash: int = 12, device: str = "auto",
                     pretrained: bool = True, workers: int = 8) -> Path:
    """Propose, score and rank same-patient pairs; write ``grouping/candidates.csv``.

    The candidate set is the union of the embedding k-NN pairs and the pHash pairs. Rows
    are sorted by ``inliers`` (descending), then ``phash_distance`` (ascending).
    """
    data_dir = Path(data_dir)
    gdir = data_dir / "grouping"
    gdir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (data_dir / "images").glob("*.png"))
    paths = [data_dir / "images" / f"{i}.png" for i in ids]

    cached_ids = json.loads((gdir / "ids.json").read_text()) if (gdir / "ids.json").exists() else None
    if cached_ids == ids and (gdir / "embeddings.npy").exists() and (gdir / "phash.npy").exists():
        emb, hashes = np.load(gdir / "embeddings.npy"), np.load(gdir / "phash.npy")
    else:
        emb = compute_embeddings(paths, resnet18_embedder(pretrained), device=_auto_device(device))
        hashes = compute_phashes(paths)
        np.save(gdir / "embeddings.npy", emb)
        np.save(gdir / "phash.npy", hashes)
        (gdir / "ids.json").write_text(json.dumps(ids))

    pairs = {(i, j) for i, j, _ in knn_pairs(emb, k)} | {(i, j) for i, j, _ in phash_pairs(hashes, max_phash)}
    pairs = sorted(pairs)

    def features(idx: int):
        return _orb_features(cv2.imread(str(paths[idx]), cv2.IMREAD_GRAYSCALE))

    needed = sorted({i for pair in pairs for i in pair})
    with ThreadPoolExecutor(max_workers=workers) as pool:  # OpenCV releases the GIL
        feats = dict(zip(needed, pool.map(features, needed)))
        inliers = list(pool.map(lambda p: _inliers(feats[p[0]], feats[p[1]]), pairs))

    rows = []
    for (i, j), n_in in zip(pairs, inliers):
        rows.append({"a": ids[i], "b": ids[j], "cosine": round(float(emb[i] @ emb[j]), 6),
                     "phash_distance": int(np.bitwise_count(hashes[i] ^ hashes[j])), "inliers": n_in})
    rows.sort(key=lambda r: (-r["inliers"], r["phash_distance"], r["a"], r["b"]))
    out = gdir / "candidates.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["a", "b", "cosine", "phash_distance", "inliers"])
        writer.writeheader()
        writer.writerows(rows)
    return out


# --------------------------------------------------------------------------------------
# Finalisation: human decisions → patient groups
# --------------------------------------------------------------------------------------

EXPECTED_REPEAT_IMAGES = 620  # 6,000 images − 5,380 patients (Chen et al., AAAI 2024)


def load_decisions(path: Path, valid_ids: set[str]) -> dict[tuple[str, str], bool | None]:
    """Read ``group_decisions.json`` into ``{(min_id, max_id): same}``.

    ``same`` is ``True`` (same patient), ``False`` (different) or ``None`` (unsure). Pair
    order is normalised; when a pair appears twice, the last decision wins. Unknown image
    ids raise ``ValueError`` listing them, so a decisions file from another dataset can
    never be applied silently.
    """
    raw = json.loads(Path(path).read_text())
    unknown = sorted({i for d in raw["decisions"] for i in (d["a"], d["b"])} - set(valid_ids))
    if unknown:
        raise ValueError(f"decisions reference unknown image ids: {', '.join(unknown)}")
    decisions: dict[tuple[str, str], bool | None] = {}
    for d in raw["decisions"]:
        a, b = sorted((d["a"], d["b"]))
        decisions[(a, b)] = d["same"]
    return decisions


def build_groups(image_ids: Sequence[str], same_pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Connected components of ``same_pairs`` (union–find); every image gets a group id.

    Group ids are ``g00000, g00001, …`` numbered in order of each group's smallest image id,
    so the numbering is deterministic and independent of input order.
    """
    parent = {i: i for i in image_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in same_pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = {}
    for i in image_ids:
        members.setdefault(find(i), []).append(i)
    order = sorted(members.values(), key=min)
    return {i: f"g{n:05d}" for n, group in enumerate(order) for i in sorted(group)}


def finalize_groups(data_dir: Path, decisions_path: Path) -> dict:
    """Turn reviewed decisions into ``groups.json`` and add a ``grouping`` report section.

    Pairs marked *same* **or unsure** are linked. Treating "unsure" as "same" is the
    conservative choice: a possible repeat patient stays inside one split, which can only
    make the test set harder, never leak.
    """
    data_dir = Path(data_dir)
    image_ids = sorted(json.loads((data_dir / "boxes.json").read_text()))
    decisions = load_decisions(decisions_path, set(image_ids))
    linked = [pair for pair, same in decisions.items() if same is not False]
    groups = build_groups(image_ids, linked)
    (data_dir / "groups.json").write_text(json.dumps(groups, indent=1, sort_keys=True) + "\n")

    sizes: dict[str, int] = {}
    for g in groups.values():
        sizes[g] = sizes.get(g, 0) + 1
    multi = [n for n in sizes.values() if n > 1]
    report = {
        "n_groups": len(sizes),
        "n_multi_image_groups": len(multi),
        "n_images_in_multi_image_groups": sum(multi),
        "n_repeat_images": sum(multi) - len(multi),
        "expected_repeat_images": EXPECTED_REPEAT_IMAGES,
        "n_pairs_reviewed": len(decisions),
        "n_same": sum(v is True for v in decisions.values()),
        "n_unsure": sum(v is None for v in decisions.values()),
        "n_different": sum(v is False for v in decisions.values()),
    }
    report_path = data_dir / "prep_report.json"
    full = json.loads(report_path.read_text()) if report_path.exists() else {}
    full["grouping"] = report
    report_path.write_text(json.dumps(full, indent=1, sort_keys=True) + "\n")
    return report
