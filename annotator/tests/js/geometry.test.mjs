/**
 * Tests for web/js/geometry.js: the maths of the view (where the picture is, how it zooms and pans).
 *
 * A *view* is {scale, tx, ty}: a point of the picture at (x, y) is drawn at the screen point
 * (x * scale + tx, y * scale + ty). Everything here is plain numbers, so no browser is needed.
 * The first seven tests are the ones the brief of the step gives; the rest pin the other rules the
 * viewer leans on (the zoom limits, the pinch, the pan limits, the walk from box to box). Run them
 * with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import {
  MAX_SCALE,
  bboxToDisplay,
  boxToRect,
  clampView,
  fitImage,
  fitRect,
  imageToScreen,
  nextBoxIndex,
  pinchView,
  screenToImage,
  zoomAt,
} from "../../web/js/geometry.js";

/** Two numbers are equal for our purposes: floating point sums are not exact. */
const close = (actual, expected, what = "value") =>
  assert.ok(Math.abs(actual - expected) < 1e-9, `${what}: expected ${expected}, got ${actual}`);

// --------------------------------------------------------------------------- the brief's tests

test("screen ↔ image round trip", () => {
  const v = { scale: 2.5, tx: 30, ty: -12 };
  const p = imageToScreen(v, 10, 20);
  assert.deepEqual(screenToImage(v, p.x, p.y), { x: 10, y: 20 });
});

test("zoomAt keeps the anchor fixed", () => {
  const v = { scale: 1.5, tx: 40, ty: -25 };
  const before = screenToImage(v, 400, 300);

  const zoomed = zoomAt(v, 2, 400, 300, 0.1);
  const after = screenToImage(zoomed, 400, 300);

  close(after.x, before.x, "x of the point under the anchor");
  close(after.y, before.y, "y of the point under the anchor");
  close(zoomed.scale, 3, "scale");
});

test("fitRect centres a box with one box-size margin", () => {
  const v = fitRect({ x0: 100, y0: 100, x1: 150, y1: 120 }, 1000, 800, 1.0);   // padded rect 50..200 × 80..140
  assert.equal(v.scale, Math.min(1000 / 150, 800 / 60));
  assert.deepEqual(imageToScreen(v, 125, 110), { x: 500, y: 400 });
});

// --------------------------------------------------------------------------- zoomAt

test("zoomAt stops at the smallest and at the largest scale", () => {
  const v = { scale: 1, tx: 0, ty: 0 };

  assert.equal(zoomAt(v, 1000, 10, 10, 0.1).scale, MAX_SCALE);          // the default largest
  assert.equal(MAX_SCALE, 16);
  assert.equal(zoomAt(v, 1000, 10, 10, 0.1, 4).scale, 4);               // a largest of our own
  assert.equal(zoomAt(v, 0.0001, 10, 10, 0.25).scale, 0.25);
});

test("zoomAt keeps the anchor fixed even when the scale is held at a limit", () => {
  const v = { scale: 3, tx: -100, ty: 50 };
  const before = screenToImage(v, 250, 125);

  const held = zoomAt(v, 10, 250, 125, 0.1, 4);      // wants 30, may only reach 4

  close(held.scale, 4, "scale");
  const after = screenToImage(held, 250, 125);
  close(after.x, before.x, "x");
  close(after.y, before.y, "y");
});

test("zoomAt gives a new view and leaves the old one alone", () => {
  const v = Object.freeze({ scale: 2, tx: 1, ty: 2 });
  const zoomed = zoomAt(v, 2, 0, 0, 0.1);
  assert.notEqual(zoomed, v);
  assert.deepEqual(v, { scale: 2, tx: 1, ty: 2 });
});

// --------------------------------------------------------------------------- fitImage and fitRect

test("fitImage shows the whole picture, centred, in a viewport of another shape", () => {
  const wide = fitImage(400, 200, 1000, 1000);       // limited by the width
  close(wide.scale, 2.5, "scale");
  assert.deepEqual(imageToScreen(wide, 0, 0), { x: 0, y: 250 });
  assert.deepEqual(imageToScreen(wide, 400, 200), { x: 1000, y: 750 });

  const tall = fitImage(200, 400, 1000, 500);        // limited by the height
  close(tall.scale, 1.25, "scale");
  close(imageToScreen(tall, 0, 0).x, 375, "left edge");
  close(imageToScreen(tall, 200, 400).x, 625, "right edge");
});

test("fitRect with no margin fills the viewport with the rect, keeping its shape", () => {
  const v = fitRect({ x0: 0, y0: 0, x1: 20, y1: 100 }, 1000, 800, 0);     // tall: the height decides
  assert.equal(v.scale, 8);
  assert.deepEqual(imageToScreen(v, 10, 50), { x: 500, y: 400 });
  assert.deepEqual(imageToScreen(v, 0, 0), { x: 500 - 80, y: 0 });
  assert.deepEqual(imageToScreen(v, 20, 100), { x: 500 + 80, y: 800 });
});

test("fitRect pads each side by that share of the rect's own size", () => {
  const rect = { x0: 100, y0: 100, x1: 140, y1: 120 };      // 40 × 20
  const half = fitRect(rect, 1000, 1000, 0.5);              // padded to 80 × 40
  assert.equal(half.scale, 1000 / 80);
  const two = fitRect(rect, 1000, 1000, 2);                 // padded to 200 × 100
  assert.equal(two.scale, 1000 / 200);
});

// --------------------------------------------------------------------------- the pinch

test("a pinch that spreads the fingers twice as far zooms twice and keeps the middle in place", () => {
  const v = { scale: 1, tx: 0, ty: 0 };
  const zoomed = pinchView(v, { x: 100, y: 100 }, { x: 200, y: 100 }, { x: 50, y: 100 }, { x: 250, y: 100 }, 0.1);

  close(zoomed.scale, 2, "scale");
  const middle = imageToScreen(zoomed, 150, 100);      // the picture point that was between the fingers
  close(middle.x, 150, "x");
  close(middle.y, 100, "y");
});

test("a pinch whose fingers also travel pans the picture along with them", () => {
  const v = { scale: 2, tx: 10, ty: 20 };
  const a0 = { x: 300, y: 300 };
  const b0 = { x: 400, y: 300 };
  const picturePoint = screenToImage(v, 350, 300);                 // under the middle of the fingers
  // the fingers keep their distance and move 70 right, 30 down
  const moved = pinchView(v, a0, b0, { x: 370, y: 330 }, { x: 470, y: 330 }, 0.1);

  close(moved.scale, 2, "scale");
  const where = imageToScreen(moved, picturePoint.x, picturePoint.y);
  close(where.x, 420, "x");
  close(where.y, 330, "y");
});

test("a pinch cannot zoom past the limits", () => {
  const v = { scale: 1, tx: 0, ty: 0 };
  const a = { x: 100, y: 100 };
  const b = { x: 110, y: 100 };

  assert.equal(pinchView(v, a, b, { x: 0, y: 100 }, { x: 1000, y: 100 }, 0.5).scale, MAX_SCALE);
  assert.equal(pinchView(v, { x: 0, y: 100 }, { x: 1000, y: 100 }, a, b, 0.5).scale, 0.5);
});

test("two fingers on the same spot do not break the pinch (no division by zero)", () => {
  const v = { scale: 1, tx: 5, ty: 6 };
  const same = { x: 100, y: 100 };
  const result = pinchView(v, same, same, { x: 120, y: 100 }, { x: 140, y: 100 }, 0.1);
  assert.ok(Number.isFinite(result.scale) && Number.isFinite(result.tx) && Number.isFinite(result.ty));
  assert.equal(result.scale, 1);
});

// --------------------------------------------------------------------------- keeping the picture in sight

test("a picture smaller than the viewport stays centred whatever the pan", () => {
  const v = clampView({ scale: 1, tx: 900, ty: -400 }, 400, 200, 1000, 800);      // 400 × 200 in 1000 × 800
  assert.deepEqual(v, { scale: 1, tx: 300, ty: 300 });
});

test("a zoomed picture can be panned until only a strip of it is left in the viewport", () => {
  const image = [4000, 3000];
  const viewport = [1000, 800];
  const keep = 200;
  const far = { scale: 1, tx: 5000, ty: 5000 };           // pushed far to the right and down
  const farBack = { scale: 1, tx: -9000, ty: -9000 };     // and far to the left and up

  assert.deepEqual(clampView(far, ...image, ...viewport, keep), { scale: 1, tx: 800, ty: 600 });
  assert.deepEqual(clampView(farBack, ...image, ...viewport, keep), { scale: 1, tx: -3800, ty: -2800 });
});

test("a view that is already allowed is not touched", () => {
  const v = { scale: 2, tx: -300, ty: -120 };
  assert.deepEqual(clampView(v, 4000, 3000, 1000, 800, 100), v);
});

test("the strip kept in sight is a quarter of the smaller side of the viewport unless said otherwise", () => {
  const v = clampView({ scale: 1, tx: 99999, ty: 0 }, 4000, 3000, 1000, 800);
  assert.equal(v.tx, 1000 - 800 / 4);
});

// --------------------------------------------------------------------------- the boxes

test("boxToRect turns a box of the server into a rect, scaled to the display image", () => {
  const box = { box_id: "img_a_b00", xmin: 50, ymin: 60, xmax: 100, ymax: 120 };
  assert.deepEqual(boxToRect(box), { x0: 50, y0: 60, x1: 100, y1: 120 });
  assert.deepEqual(boxToRect(box, 0.5), { x0: 25, y0: 30, x1: 50, y1: 60 });
});

// --------------------------------------------------------------------------- the masks of annotations

test("bboxToDisplay is the bbox itself on a picture that is not shrunk", () => {
  assert.deepEqual(bboxToDisplay([50, 60, 100, 120]), { x0: 50, y0: 60, x1: 100, y1: 120 });
  assert.deepEqual(bboxToDisplay([50, 60, 100, 120], 1), { x0: 50, y0: 60, x1: 100, y1: 120 });
});

test("bboxToDisplay covers the display pixels the server puts the original pixels in", () => {
  // annotator/annotator/domain/masks.py (Mask.place): the original pixel X is in the display pixel
  // floor((X + 0.5) * scale). At 0.5, the original pixels 3..8 (x0 3, x1 9) fall in the display
  // pixels 1..4.
  assert.deepEqual(bboxToDisplay([3, 3, 9, 9], 0.5), { x0: 1, y0: 1, x1: 5, y1: 5 });
  // at 0.75, three display pixels for every four original ones
  assert.deepEqual(bboxToDisplay([0, 0, 4, 8], 0.75), { x0: 0, y0: 0, x1: 3, y1: 6 });
});

test("bboxToDisplay never makes a rect with no pixel in it, however much the picture is shrunk", () => {
  const rect = bboxToDisplay([10, 10, 11, 11], 0.1);       // one original pixel, a tenth of a display pixel
  assert.ok(rect.x1 - rect.x0 >= 1 && rect.y1 - rect.y0 >= 1, JSON.stringify(rect));
});

const boxes = (...resolved) => resolved.map((done) => ({ resolved: done }));

test("nextBoxIndex goes to the next box that is not resolved, skipping the resolved ones", () => {
  const list = boxes(true, false, false, true);       // only 1 and 2 are still to do
  assert.equal(nextBoxIndex(list, -1, 1), 1);         // from "no box yet"
  assert.equal(nextBoxIndex(list, 1, 1), 2);
  assert.equal(nextBoxIndex(list, 2, 1), 1);          // past the end it starts again from the top
});

test("nextBoxIndex backwards starts from the last box and also wraps", () => {
  const list = boxes(true, false, false, true);
  assert.equal(nextBoxIndex(list, -1, -1), 2);        // "Previous" before any box: the last one to do
  assert.equal(nextBoxIndex(list, 2, -1), 1);
  assert.equal(nextBoxIndex(list, 1, -1), 2);
});

test("before any box has been visited, next starts at the first box and previous at the last", () => {
  const allToDo = boxes(false, false, false);
  assert.equal(nextBoxIndex(allToDo, -1, 1), 0);
  assert.equal(nextBoxIndex(allToDo, -1, -1), 2);
});

test("nextBoxIndex stays on the only box that is left, and says -1 when none is left", () => {
  assert.equal(nextBoxIndex(boxes(true, false, true), 1, 1), 1);
  assert.equal(nextBoxIndex(boxes(true, true), -1, 1), -1);
  assert.equal(nextBoxIndex([], -1, 1), -1);
});
