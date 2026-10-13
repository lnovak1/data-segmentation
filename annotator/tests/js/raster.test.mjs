/**
 * Tests for web/js/raster.js: the pixel maths of the drawing (lasso fill, the box around what is
 * drawn, the width of a Pencil stroke, and the rectangles that say which pixels a stroke touched).
 *
 * What they guard: the lasso fills exactly the pixels whose *centre* is inside the outline, with
 * the nonzero winding rule (whatever the outline goes around is filled, even where it overshoots
 * its start or goes round twice), and in the
 * coordinates of the region it was asked for; a pixel counts as drawn from alpha 128 up, the same
 * rule as the server's (`THRESHOLD` in annotator/annotator/infrastructure/png_codec.py), so what
 * the iPad calls empty the server calls empty.
 * Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import {
  binarize,
  clipRect,
  coveringRect,
  maskBBox,
  rasterizePolygon,
  strokeWidth,
  unionRect,
} from "../../web/js/raster.js";

/** How many pixels of a mask are 1. */
const count = (mask) => mask.reduce((sum, value) => sum + value, 0);

/** The value of the pixel (x, y) of a mask that is `width` pixels wide. */
const at = (mask, width, x, y) => mask[y * width + x];

// --------------------------------------------------------------------------- rasterizePolygon

test("rasterize 10×10 square", () =>
  assert.equal(rasterizePolygon([{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }], 0, 0, 12, 12)
    .reduce((a, b) => a + b), 100));

test("rasterize right triangle ≈ half", () => {
  // legs of 20: half of 20 x 20 is 200
  const mask = rasterizePolygon([{ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 0, y: 20 }], 0, 0, 20, 20);
  const filled = count(mask);
  assert.ok(Math.abs(filled - 200) <= 20, `expected about 200 pixels, got ${filled}`);
});

test("nonzero fills a self-overlapping pentagram completely", () => {
  // A five-pointed star drawn in one line (each corner joined to the next but one) around (50, 50):
  // the line goes round its middle twice, and the nonzero rule fills it like the points.
  const corner = (k) => {
    const angle = ((-90 + 144 * k) * Math.PI) / 180;
    return { x: 50 + 40 * Math.cos(angle), y: 50 + 40 * Math.sin(angle) };
  };
  const star = [0, 1, 2, 3, 4].map(corner);
  const mask = rasterizePolygon(star, 0, 0, 100, 100);

  assert.equal(at(mask, 100, 50, 50), 1, "the centre pixel, which the line goes round twice");
  // The top point runs from (50, 10) down to the middle; 10 pixels below its tip it is about 7 pixels wide.
  assert.equal(at(mask, 100, 49, 20), 1, "a pixel in the top point");
  assert.equal(at(mask, 100, 50, 20), 1, "a pixel in the top point");
  assert.equal(at(mask, 100, 5, 5), 0, "a pixel outside the star");
});

test("an overshooting or double-looped lasso fills the whole traced region", () => {
  // A lasso round a circle about (20, 20), radius 15, one corner every 10 degrees. Drawn by hand, a
  // lasso often goes on past where it began (here a quarter turn more: the outline is then closed by
  // a straight line from 90 degrees back to 0), or goes round twice. Neither may leave anything out.
  const ring = [];
  for (let degrees = 0; degrees < 360; degrees += 10) {
    const angle = (degrees * Math.PI) / 180;
    ring.push({ x: 20 + 15 * Math.cos(angle), y: 20 + 15 * Math.sin(angle) });
  }
  const once = count(rasterizePolygon(ring, 0, 0, 40, 40));
  assert.ok(once > 650 && once < 760, `a disc of radius 15 is about 700 pixels, not ${once}`);

  const overshoot = [...ring, ...ring.slice(0, 10)];      // round, then on to 90 degrees again
  const twice = [...ring, ...ring];
  assert.equal(count(rasterizePolygon(overshoot, 0, 0, 40, 40)), once, "overshooting by a quarter turn");
  assert.equal(count(rasterizePolygon(twice, 0, 0, 40, 40)), once, "going round twice");
});

test("the region is local: pixel (0, 0) of the answer is the pixel (x0, y0) of the image", () => {
  const square = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }];
  const mask = rasterizePolygon(square, 5, 7, 10, 10);
  assert.equal(mask.length, 100);
  assert.equal(count(mask), 5 * 3, "only image pixels 5..9 x 7..9 of the square are in the region");
  assert.equal(at(mask, 10, 0, 0), 1, "image pixel (5, 7)");
  assert.equal(at(mask, 10, 4, 2), 1, "image pixel (9, 9)");
  assert.equal(at(mask, 10, 5, 0), 0, "image pixel (10, 7) is right of the square");
  assert.equal(at(mask, 10, 0, 3), 0, "image pixel (5, 10) is below the square");
});

test("a pixel is filled when its centre is inside, however little of it that is", () => {
  // From 0.4 to 1.6 the outline holds the centres (0.5, 0.5) ... (1.5, 1.5) of four pixels;
  // from 0.6 to 1.4 it holds none, though it covers most of the pixel (1, 1).
  const square = (low, high) => [{ x: low, y: low }, { x: high, y: low }, { x: high, y: high }, { x: low, y: high }];
  assert.deepEqual([...rasterizePolygon(square(0.4, 1.6), 0, 0, 3, 3)], [1, 1, 0, 1, 1, 0, 0, 0, 0]);
  assert.equal(count(rasterizePolygon(square(0.6, 1.4), 0, 0, 3, 3)), 0);
});

test("the direction the outline was drawn in makes no difference", () => {
  const clockwise = [{ x: 2, y: 1 }, { x: 9, y: 3 }, { x: 7, y: 9 }, { x: 1, y: 6 }];
  const anticlockwise = [...clockwise].reverse();
  const filled = rasterizePolygon(clockwise, 0, 0, 10, 10);
  assert.ok(count(filled) > 30, "the quadrilateral covers about 40 pixels");
  assert.deepEqual(rasterizePolygon(anticlockwise, 0, 0, 10, 10), filled);
});

test("an outline of fewer than three points encloses nothing", () => {
  assert.equal(count(rasterizePolygon([], 0, 0, 4, 4)), 0);
  assert.equal(count(rasterizePolygon([{ x: 0, y: 0 }, { x: 4, y: 4 }], 0, 0, 4, 4)), 0);
});

// --------------------------------------------------------------------------- maskBBox

test("maskBBox respects threshold", () => {
  // one alpha value per pixel, 4 wide and 3 high
  const alpha = new Uint8ClampedArray([
    0, 127, 0, 0,
    0, 0, 128, 0,
    0, 0, 0, 255,
  ]);
  assert.deepEqual(maskBBox(alpha, 4, 3), { x0: 2, y0: 1, x1: 4, y1: 3 }, "127 is below the line, 128 is on it");
  assert.deepEqual(maskBBox(alpha, 4, 3, 100), { x0: 1, y0: 0, x1: 4, y1: 3 }, "with the line at 100, 127 counts");
  assert.deepEqual(maskBBox(alpha, 4, 3, 256), null, "nothing reaches 256");
});

test("maskBBox leaves x1 and y1 out of the box, so its size is x1 - x0 by y1 - y0", () => {
  const alpha = new Uint8ClampedArray(5 * 4);
  alpha[1 * 5 + 2] = 255;      // the pixel (2, 1) alone
  assert.deepEqual(maskBBox(alpha, 5, 4), { x0: 2, y0: 1, x1: 3, y1: 2 });
});

test("maskBBox is null when nothing is drawn", () => {
  assert.equal(maskBBox(new Uint8ClampedArray(12), 4, 3), null);
});

test("maskBBox reads the alpha of RGBA pixels (an ImageData's data) and ignores their colour", () => {
  // 3 x 2 pixels, red green blue alpha each: a white pixel that is nearly transparent does not count
  const rgba = new Uint8ClampedArray([
    255, 255, 255, 20, /**/ 0, 0, 0, 0, /*******/ 0, 0, 0, 0,
    0, 0, 0, 0, /*******/ 0, 0, 0, 0, /*******/ 0, 220, 255, 200,
  ]);
  assert.deepEqual(maskBBox(rgba, 3, 2), { x0: 2, y0: 1, x1: 3, y1: 2 });
});

test("maskBBox refuses an array that is not the size of the picture", () => {
  assert.throws(() => maskBBox(new Uint8ClampedArray(7), 2, 2), RangeError);
});

// --------------------------------------------------------------------------- strokeWidth

test("strokeWidth uses 0.5 when pressure is 0", () => assert.equal(strokeWidth(10, 0), 6.5));

test("strokeWidth grows from 30 % of the base size at the lightest touch to the full size at the hardest", () => {
  assert.equal(strokeWidth(10, 1), 10);
  assert.equal(strokeWidth(20, 0.25), 9.5);      // 20 x (0.3 + 0.7 x 0.25)
  assert.equal(strokeWidth(10, 0.5), 6.5);
});

test("strokeWidth treats a pressure that is missing like the middle one", () => {
  assert.equal(strokeWidth(10, undefined), 6.5);
  assert.equal(strokeWidth(10, Number.NaN), 6.5);
});

// --------------------------------------------------------------------------- rectangles

test("coveringRect is the smallest box of whole pixels around the points, grown by the margin", () => {
  assert.deepEqual(coveringRect([{ x: 1.2, y: 3.7 }, { x: 4.5, y: 2 }], 1), { x0: 0, y0: 1, x1: 6, y1: 5 });
  assert.deepEqual(coveringRect([{ x: 3, y: 4 }]), { x0: 3, y0: 4, x1: 3, y1: 4 }, "one whole point, no margin: a box with no area");
  assert.equal(coveringRect([]), null);
});

test("clipRect keeps the part of a box that is on the picture", () => {
  assert.deepEqual(clipRect({ x0: -5, y0: 2, x1: 8, y1: 30 }, 10, 20), { x0: 0, y0: 2, x1: 8, y1: 20 });
  assert.equal(clipRect({ x0: 10, y0: 0, x1: 15, y1: 5 }, 10, 20), null, "just right of the picture");
  assert.equal(clipRect({ x0: -9, y0: -9, x1: -1, y1: 3 }, 10, 20), null, "left of the picture");
  assert.equal(clipRect({ x0: 3, y0: 4, x1: 3, y1: 4 }, 10, 20), null, "a box with no area");
});

test("unionRect is the smallest box that holds both, and a missing box is no box", () => {
  const a = { x0: 0, y0: 5, x1: 4, y1: 9 };
  const b = { x0: 2, y0: 1, x1: 7, y1: 6 };
  assert.deepEqual(unionRect(a, b), { x0: 0, y0: 1, x1: 7, y1: 9 });
  assert.deepEqual(unionRect(null, b), b);
  assert.deepEqual(unionRect(a, null), a);
  assert.equal(unionRect(null, null), null);
});

// --------------------------------------------------------------------------- binarize

test("binarize makes each pixel either the colour, fully opaque, or fully transparent", () => {
  const rgba = new Uint8ClampedArray([
    0, 220, 255, 200,      // the drawing's colour, opaque enough: drawn
    0, 220, 255, 100,      // the same colour, too transparent (an anti-aliased edge): empty
    255, 255, 255, 128,    // exactly on the line: drawn
  ]);
  binarize(rgba, [255, 255, 255]);
  assert.deepEqual([...rgba], [255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255]);
});

test("binarize reads the server's masks too: opaque, white where drawn and black elsewhere", () => {
  const rgba = new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]);
  binarize(rgba, [0, 220, 255]);
  assert.deepEqual([...rgba], [0, 220, 255, 255, 0, 0, 0, 0]);
});
