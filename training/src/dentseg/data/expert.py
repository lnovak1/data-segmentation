"""Read the expert's lesion masks from the annotator's COCO export.

The annotator (``annotator/``, v2) exports one COCO JSON file per snapshot
(``exports/<project>/<project>-coco-<UTC>Z.json``); the training config names the exact file,
so every result stays traceable to the labels it used. Nothing is read from the annotator's
database. The contract is spec 2026-10-11 §3.3:

**Which images.** Only images whose ``status`` is ``"done"``.

**Label mapping.** The expert names labels freely, so ``label_map`` sends each category
*name* to ``"decay"`` (pixel 1), ``"background"`` (0) or ``"ignore"`` (255). A label used on a
done image but missing from the map raises :class:`UnmappedLabelError` — a new label can
never be silently mis-scored.

**Pixel rules** (where annotations overlap):

* the **smallest** annotation decides the pixel (a lesion drawn inside a restoration wins);
  for equal areas, the **lower id** (the older annotation) wins;
* an annotation flagged ``attributes.unsure`` never beats a certain one;
* a pixel covered **only** by unsure annotations is 255 (ignore): neither rewarded nor
  penalised.

**Corrected boxes.** For lesion-level detection with expert-corrected labels, boxes the expert
marked ``wrong_box`` are removed and lesions the boxes missed (``attributes.source ==
"expert_added"``, mapped to decay) are added as boxes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from dentseg.data.voc import Box

VALUES = {"decay": 1, "background": 0, "ignore": 255}


class UnmappedLabelError(ValueError):
    """The export uses a category name that ``label_map`` does not map."""


@dataclass
class ExpertLabels:
    """The done images of one export and the rules to turn their annotations into labels."""

    done_ids: list[str]
    _images: dict[str, dict] = field(default_factory=dict, repr=False)
    _annotations: dict[str, list[dict]] = field(default_factory=dict, repr=False)
    _cat_value: dict[int, int] = field(default_factory=dict, repr=False)

    def mask(self, image_id: str) -> np.ndarray:
        """Full-resolution uint8 mask: 1 = decay, 0 = background, 255 = ignore."""
        info = self._images[image_id]
        h, w = info["height"], info["width"]
        out = np.zeros((h, w), np.uint8)
        # Paint from the weakest to the strongest claim so the strongest is written last:
        # unsure before certain; within each, larger area before smaller; equal area: higher id first.
        anns = sorted(self._annotations.get(image_id, []),
                      key=lambda a: (not a["attributes"].get("unsure", False), -a["area"], -a["id"]))
        for a in anns:
            pixels = mask_utils.decode(a["segmentation"]).astype(bool)
            if a["attributes"].get("unsure", False):
                out[pixels] = 255  # provisional: overwritten by any certain annotation below
            else:
                out[pixels] = self._cat_value[a["category_id"]]
        return out

    def corrected_boxes(self, image_id: str, original: list[Box]) -> list[Box]:
        """``original`` minus the expert's wrong boxes, plus boxes of expert-added decay lesions."""
        wrong = {b["box_id"] for b in self._images[image_id].get("reference_boxes", []) if b.get("wrong_box")}
        out = [b for b in original if b.box_id not in wrong]
        for a in self._annotations.get(image_id, []):
            if a["attributes"].get("source") == "expert_added" and self._cat_value[a["category_id"]] == 1:
                x, y, w, h = (int(round(v)) for v in a["bbox"])
                out.append(Box(f"{image_id}_expert{a['id']}", x, y, x + w, y + h))
        return out


def load_expert(coco_path: Path | None, label_map: dict[str, str]) -> ExpertLabels:
    """Load a COCO export, keeping done images and validating the label map.

    ``coco_path=None`` means "no expert labels yet" (empty result); a path that does not exist
    is an error, so a typo can never silently drop the primary result.
    """
    bad = sorted(f"{k}→{v}" for k, v in label_map.items() if v not in VALUES)
    if bad:
        raise ValueError(f"label_map values must be decay/background/ignore, got: {', '.join(bad)}")
    if coco_path is None:
        return ExpertLabels(done_ids=[])
    if not Path(coco_path).exists():
        raise FileNotFoundError(f"expert COCO export not found: {coco_path}")
    data = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    images = {img["id"]: img for img in data["images"] if img.get("status") == "done"}
    names = {c["id"]: c["name"] for c in data["categories"]}
    annotations: dict[str, list[dict]] = {}
    used: set[str] = set()
    for a in data["annotations"]:
        if a["image_id"] in images:
            key = images[a["image_id"]]["image_key"]
            annotations.setdefault(key, []).append(a)
            used.add(names[a["category_id"]])
    unmapped = sorted(used - set(label_map))
    if unmapped:
        raise UnmappedLabelError(f"labels missing from expert_label_map: {', '.join(unmapped)}")
    cat_value = {cid: VALUES[label_map[name]] for cid, name in names.items() if name in label_map}
    by_key = {img["image_key"]: img for img in images.values()}
    return ExpertLabels(sorted(by_key), by_key, annotations, cat_value)
