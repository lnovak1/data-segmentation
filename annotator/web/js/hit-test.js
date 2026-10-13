/**
 * hit-test.js: what is under the Pencil when it taps the picture outside drawing mode.
 *
 * Outside drawing mode the Pencil never paints; a tap of it *selects* (modes.js, "select-at"). The
 * image screen asks, in this order:
 *
 *  1. **an annotation** (`annotationAt`): one whose mask has the tapped pixel painted. Not its
 *     rectangle: the hole in the middle of a ring-shaped annotation is not the annotation. Where
 *     several overlap, the **smallest** wins, and for the same area the **lower number** (the older
 *     one). That is the rule the training study applies to the exported masks to give each
 *     overlapping pixel to one annotation (annotator/README.md, "Exporting a training set"), so the
 *     annotation a tap selects is the one the training label shows there;
 *  2. otherwise **a box** (`boxAt`): one whose rectangle holds the point, or whose outline is
 *     within `slop` of it, since a thin dashed line is hard to hit exactly. Where boxes overlap, the
 *     smallest wins too (a box drawn inside another one can still be picked), and for the same size
 *     the first in the list;
 *  3. otherwise nothing, which clears the selection.
 *
 * The point is in the pixels of the **display image** (what viewer.js reports). Both functions are
 * plain arithmetic, so Node tests them (tests/js/hit-test.test.mjs); where the masks come from is
 * saved-layer.js's business.
 */

/**
 * The annotation whose mask is painted under a point of the display image.
 *
 * Each mask is given where it sits on the display image and which of its pixels are painted:
 * `inside[row * width + column]` is 1 for a painted pixel. The pixel under the point (x, y) is
 * (floor(x), floor(y)).
 *
 * @param {{id: number, area: number, x0: number, y0: number, width: number, height: number,
 *   inside: Uint8Array}[]} masks the masks that can be selected (the visible ones); `area` is the
 *   annotation's area as the server counts it, `id` its number
 * @param {number} x display pixels
 * @param {number} y
 * @returns {number | null} the `id` of the annotation, or null when no mask is painted there
 */
export function annotationAt(masks, x, y) {
  const px = Math.floor(x);
  const py = Math.floor(y);
  let best = null;
  for (const mask of masks) {
    const column = px - mask.x0;
    const row = py - mask.y0;
    if (column < 0 || row < 0 || column >= mask.width || row >= mask.height) continue;
    if (mask.inside[row * mask.width + column] !== 1) continue;
    if (best === null || mask.area < best.area || (mask.area === best.area && mask.id < best.id)) best = mask;
  }
  return best === null ? null : best.id;
}

/**
 * The box under a point of the display image, or near enough to it.
 *
 * @param {{box_id: string, xmin: number, ymin: number, xmax: number, ymax: number}[]} boxes as the
 *   server gives them, in the pixels of the original file (xmax and ymax not included)
 * @param {number} x display pixels
 * @param {number} y
 * @param {number} [scale] the image's `display_scale`: a box is drawn at its coordinates times this
 * @param {number} [slop] how far outside its outline a point may be and still count, in display
 *   pixels (the image screen makes it a fixed size on the screen, whatever the zoom)
 * @returns {string | null} the `box_id`, or null
 */
export function boxAt(boxes, x, y, scale = 1, slop = 0) {
  let best = null;
  let bestArea = Infinity;
  for (const box of boxes) {
    const x0 = box.xmin * scale - slop;
    const y0 = box.ymin * scale - slop;
    const x1 = box.xmax * scale + slop;
    const y1 = box.ymax * scale + slop;
    if (x < x0 || y < y0 || x >= x1 || y >= y1) continue;
    const area = (box.xmax - box.xmin) * (box.ymax - box.ymin);
    if (area < bestArea) {      // "<", not "<=": for the same size the first in the list stays
      best = box;
      bestArea = area;
    }
  }
  return best === null ? null : best.box_id;
}
