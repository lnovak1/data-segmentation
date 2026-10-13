/**
 * geometry.js: the maths of the view. Where the picture is on the screen, and how it moves.
 *
 * A **view** says how the picture is placed in the *viewport* (the drawing area), with three numbers:
 *
 *     {scale, tx, ty}      the picture point (x, y) is drawn at the screen point
 *                          (x * scale + tx, y * scale + ty)
 *
 * `scale` is how many screen pixels one picture pixel takes (0.4: the picture is shown smaller,
 * 4: each of its pixels is a 4 x 4 square), and (tx, ty) is where the picture's top-left corner
 * lands. "Screen" means the CSS pixels of the viewport, measured from its top-left corner; the
 * "picture" is the display image (see annotator/annotator/infrastructure/display_images.py), whose
 * pixels are the unit of every coordinate here.
 *
 * Everything in this file is a plain function of numbers: it gives a new view and never changes
 * the one it is given, and it needs no browser, so Node tests it (tests/js/geometry.test.mjs).
 * viewer.js is what puts these functions to work on touches, the wheel and the canvas.
 */

/** The largest scale: one picture pixel is 16 screen pixels wide, more than anyone needs to see. */
export const MAX_SCALE = 16;

/** The number closest to `value` that lies between `low` and `high`. */
function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

// --------------------------------------------------------------------------- between the two spaces

/**
 * The picture point that is drawn at a screen point.
 *
 * @param {{scale: number, tx: number, ty: number}} view
 * @param {number} sx screen x
 * @param {number} sy screen y
 * @returns {{x: number, y: number}}
 */
export function screenToImage(view, sx, sy) {
  return { x: (sx - view.tx) / view.scale, y: (sy - view.ty) / view.scale };
}

/**
 * The screen point at which a picture point is drawn.
 *
 * @param {{scale: number, tx: number, ty: number}} view
 * @param {number} x picture x
 * @param {number} y picture y
 * @returns {{x: number, y: number}}
 */
export function imageToScreen(view, x, y) {
  return { x: x * view.scale + view.tx, y: y * view.scale + view.ty };
}

// --------------------------------------------------------------------------- zooming

/**
 * Zoom by a factor, so that the picture point under a screen point stays under it.
 *
 * That is what makes a zoom feel right: the point you pinch or point at with the wheel does not
 * run away. The new scale is the old one times `factor`, held between `minScale` and `maxScale`;
 * if it is held, the anchor still stays where it was.
 *
 * Derivation: the picture point under the anchor is p = (s - t) / scale. After the zoom it must
 * still be at s, so s = p * newScale + newT, which gives newT = s - (s - t) * newScale / scale.
 *
 * @param {{scale: number, tx: number, ty: number}} view
 * @param {number} factor 2 doubles the scale, 0.5 halves it
 * @param {number} sx screen x of the anchor
 * @param {number} sy screen y of the anchor
 * @param {number} minScale the smallest scale allowed
 * @param {number} [maxScale] the largest scale allowed
 * @returns {{scale: number, tx: number, ty: number}} a new view
 */
export function zoomAt(view, factor, sx, sy, minScale, maxScale = MAX_SCALE) {
  const scale = clamp(view.scale * factor, minScale, maxScale);
  const ratio = scale / view.scale;
  return { scale, tx: sx - (sx - view.tx) * ratio, ty: sy - (sy - view.ty) * ratio };
}

/**
 * The view that a two-finger gesture makes, given where the fingers began and where they are now.
 *
 * The picture point that was midway between the fingers when they touched down stays midway
 * between them, so moving both fingers pans, spreading them zooms, and doing both does both. The
 * scale changes by the ratio of the distances between the fingers. Working from the *beginning*
 * of the gesture (`view0` and the first positions) rather than from the last movement means that
 * small errors do not pile up, and that holding a scale limit and letting go of it is smooth.
 *
 * @param {{scale: number, tx: number, ty: number}} view0 the view when the gesture began
 * @param {{x: number, y: number}} a0 where the first finger began
 * @param {{x: number, y: number}} b0 where the second finger began
 * @param {{x: number, y: number}} a1 where the first finger is now
 * @param {{x: number, y: number}} b1 where the second finger is now
 * @param {number} minScale
 * @param {number} [maxScale]
 * @returns {{scale: number, tx: number, ty: number}} a new view
 */
export function pinchView(view0, a0, b0, a1, b1, minScale, maxScale = MAX_SCALE) {
  const before = Math.hypot(b0.x - a0.x, b0.y - a0.y);
  const now = Math.hypot(b1.x - a1.x, b1.y - a1.y);
  const ratio = before > 0 ? now / before : 1;      // two fingers on one spot say nothing about zoom
  const scale = clamp(view0.scale * ratio, minScale, maxScale);

  const anchor = screenToImage(view0, (a0.x + b0.x) / 2, (a0.y + b0.y) / 2);
  return {
    scale,
    tx: (a1.x + b1.x) / 2 - anchor.x * scale,
    ty: (a1.y + b1.y) / 2 - anchor.y * scale,
  };
}

// --------------------------------------------------------------------------- fitting

/**
 * The view that shows a whole picture in the viewport, as large as it can be, in the middle.
 *
 * @param {number} imgW the picture's width in its pixels
 * @param {number} imgH the picture's height
 * @param {number} viewportW the viewport's width in screen pixels
 * @param {number} viewportH the viewport's height
 * @returns {{scale: number, tx: number, ty: number}}
 */
export function fitImage(imgW, imgH, viewportW, viewportH) {
  const scale = Math.min(viewportW / imgW, viewportH / imgH);
  return { scale, tx: (viewportW - imgW * scale) / 2, ty: (viewportH - imgH * scale) / 2 };
}

/**
 * The view that shows a rectangle of the picture (a box, a lesion) in the middle of the viewport,
 * with room around it.
 *
 * The rectangle is first padded on every side by `marginFactor` times its own size (1.0: a margin
 * as wide as the box itself, so the box takes a third of the width), then that padded rectangle is
 * made as large as the viewport allows without changing its shape.
 *
 * @param {{x0: number, y0: number, x1: number, y1: number}} rect in picture pixels, x1 and y1 beyond the edge
 * @param {number} viewportW
 * @param {number} viewportH
 * @param {number} [marginFactor]
 * @returns {{scale: number, tx: number, ty: number}}
 */
export function fitRect(rect, viewportW, viewportH, marginFactor = 1.0) {
  const width = rect.x1 - rect.x0;
  const height = rect.y1 - rect.y0;
  const scale = Math.min(
    viewportW / (width + 2 * marginFactor * width),
    viewportH / (height + 2 * marginFactor * height));
  // the padding is the same on both sides, so the padded rectangle has the same centre
  const centreX = (rect.x0 + rect.x1) / 2;
  const centreY = (rect.y0 + rect.y1) / 2;
  return { scale, tx: viewportW / 2 - centreX * scale, ty: viewportH / 2 - centreY * scale };
}

// --------------------------------------------------------------------------- not losing the picture

/**
 * Hold a view where the picture can still be found.
 *
 * One finger on the glass pans, and nothing stops it going on: without a limit the picture can be
 * pushed right off the screen and the person is left looking at black. For each direction on its
 * own:
 *
 *  - a picture smaller than the viewport (zoomed out to the whole of it) stays centred;
 *  - a larger one can be panned until only a strip of `keep` pixels of it is left in the viewport.
 *    That is far enough to bring a lesion at the very edge of the picture to the middle.
 *
 * @param {{scale: number, tx: number, ty: number}} view
 * @param {number} imgW the picture's width in its pixels
 * @param {number} imgH
 * @param {number} viewportW the viewport's width in screen pixels
 * @param {number} viewportH
 * @param {number} [keep] the strip of picture that must stay in the viewport, in screen pixels
 *   (default: a quarter of the smaller side of the viewport)
 * @returns {{scale: number, tx: number, ty: number}} a new view
 */
export function clampView(view, imgW, imgH, viewportW, viewportH, keep = Math.min(viewportW, viewportH) / 4) {
  return {
    scale: view.scale,
    tx: clampAxis(view.tx, imgW * view.scale, viewportW, keep),
    ty: clampAxis(view.ty, imgH * view.scale, viewportH, keep),
  };
}

/**
 * One direction of `clampView`. `size` is the picture's length that way on the screen, `viewport`
 * the viewport's, and `t` where the picture's near edge is.
 */
function clampAxis(t, size, viewport, keep) {
  if (size <= viewport) return (viewport - size) / 2;
  // far edge at least `keep` inside the viewport's near edge, near edge at least `keep` inside the far
  return clamp(t, keep - size, viewport - keep);
}

// --------------------------------------------------------------------------- the boxes

/**
 * A box of the server as a rectangle of the display image.
 *
 * The server gives a box as {xmin, ymin, xmax, ymax} in the pixels of the original file. The
 * viewer works in the pixels of the display image, which is the original times `display_scale`
 * (1.0 for the images that are not shrunk), so the box is multiplied by it.
 *
 * @param {{xmin: number, ymin: number, xmax: number, ymax: number}} box
 * @param {number} [scale] the image's `display_scale`
 * @returns {{x0: number, y0: number, x1: number, y1: number}}
 */
export function boxToRect(box, scale = 1) {
  return { x0: box.xmin * scale, y0: box.ymin * scale, x1: box.xmax * scale, y1: box.ymax * scale };
}

/**
 * Where the mask of an annotation is on the display image.
 *
 * The server gives an annotation's `bbox` as `[x0, y0, x1, y1]` in the pixels of the original file
 * (`x1` and `y1` not included), and keeps its mask at that size. On the display image, which is
 * `scale` times as large, the mask covers the display pixels that the server puts those original
 * pixels in. `Mask.place` (annotator/annotator/domain/masks.py) says which: the original pixel X
 * is in the display pixel `floor((X + 0.5) * scale)`, the one that holds its centre. So the first
 * column is that of `x0`, and the last that of `x1 - 1`:
 *
 *     x0' = floor((x0 + 0.5) * scale)          x1' = floor((x1 - 0.5) * scale) + 1
 *
 * (and the same for y). With `scale` 1 the rect is the bbox itself. However small the scale, the
 * rect keeps at least one pixel each way, since a mask has at least one pixel.
 *
 * @param {[number, number, number, number]} bbox `[x0, y0, x1, y1]` in the pixels of the original
 * @param {number} [scale] the image's `display_scale`
 * @returns {{x0: number, y0: number, x1: number, y1: number}} whole display pixels, x1 and y1 not included
 */
export function bboxToDisplay([x0, y0, x1, y1], scale = 1) {
  return {
    x0: Math.floor((x0 + 0.5) * scale),
    y0: Math.floor((y0 + 0.5) * scale),
    x1: Math.floor((x1 - 0.5) * scale) + 1,
    y1: Math.floor((y1 - 0.5) * scale) + 1,
  };
}

/**
 * Which box the "Next box" and "Previous box" buttons go to: the nearest one in that direction
 * that is not resolved yet, coming back round to the other end of the list if need be.
 *
 * `current` is the box the person is at, or -1 if no box has been visited yet; then "next" starts
 * at the first box and "previous" at the last. The box the person is at is the last one tried, so
 * if it is the only one left, it is the answer.
 *
 * @param {{resolved: boolean}[]} boxes in the order of the server's list
 * @param {number} current index of the box the person is at, or -1
 * @param {1 | -1} direction 1 for the next box, -1 for the previous one
 * @returns {number} the index of the box, or -1 if every box is resolved (or there are none)
 */
export function nextBoxIndex(boxes, current, direction) {
  const count = boxes.length;
  const start = current >= 0 ? current : direction > 0 ? -1 : count;
  for (let step = 1; step <= count; step++) {
    const index = (((start + direction * step) % count) + count) % count;      // % can be negative in JS
    if (!boxes[index].resolved) return index;
  }
  return -1;
}
