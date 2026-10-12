/**
 * Tests for web/js/lut.js: brightness, contrast, gamma and invert, as a table of 256 numbers.
 *
 * A *LUT* (look-up table) answers "this grey level becomes that one" for every level 0..255, so
 * adjusting a whole X-ray is a single pass that reads each pixel's answer from the table. The
 * first four tests are the ones the brief of the step gives. The rest pin the order of the steps
 * (invert, then contrast and brightness, then gamma), the pass over the pixels, and the tidying
 * of adjustments that come from storage. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import {
  ADJUSTMENT_LIMITS,
  NO_ADJUSTMENTS,
  applyLut,
  buildLut,
  isIdentity,
  normalizeAdjustments,
} from "../../web/js/lut.js";

// --------------------------------------------------------------------------- the brief's tests

test("LUT identity", () => assert.deepEqual([...buildLut({})], [...Array(256).keys()]));

test("LUT invert", () => {
  const l = buildLut({ invert: true });
  assert.equal(l[0], 255);
  assert.equal(l[255], 0);
});

test("LUT gamma 2 at mid-gray", () =>
  assert.equal(buildLut({ gamma: 2 })[128], Math.round(255 * Math.sqrt(128 / 255))));

test("LUT contrast clamps", () => {
  const l = buildLut({ contrast: 3 });
  assert.equal(l[0], 0);
  assert.equal(l[255], 255);
});

// --------------------------------------------------------------------------- the table

test("a LUT is 256 bytes, one answer for each grey level", () => {
  const l = buildLut({ brightness: 0.1, contrast: 1.7, gamma: 1.3 });
  assert.ok(l instanceof Uint8Array);
  assert.equal(l.length, 256);
});

test("brightness moves every grey the same way, and stops at black and at white", () => {
  const brighter = buildLut({ brightness: 0.2 });
  assert.equal(brighter[0], 51);                 // 0.2 of the range
  assert.equal(brighter[128], 179);              // 128 + 51
  assert.equal(brighter[255], 255);              // would be 306: held at white

  const darker = buildLut({ brightness: -0.2 });
  assert.equal(darker[0], 0);                    // held at black
  assert.equal(darker[255], 204);                // 255 - 51
});

test("contrast below 1 squeezes the greys towards the middle", () => {
  const flat = buildLut({ contrast: 0.5 });
  assert.equal(flat[0], 64);                     // 0.25 of the range
  assert.equal(flat[255], 191);                  // 0.75 of the range
  assert.ok(flat[128] >= 127 && flat[128] <= 129);   // the middle stays in the middle
});

test("gamma above 1 lifts the mid-tones, below 1 darkens them, and neither moves black or white", () => {
  const lifted = buildLut({ gamma: 2 });
  const darkened = buildLut({ gamma: 0.5 });
  assert.ok(lifted[128] > 128);
  assert.ok(darkened[128] < 128);
  for (const l of [lifted, darkened]) {
    assert.equal(l[0], 0);
    assert.equal(l[255], 255);
  }
});

test("invert comes before brightness: white turned black is then lifted", () => {
  // Were the invert the last step, white would be lifted to white first and become black.
  assert.equal(buildLut({ invert: true, brightness: 0.2 })[255], 51);
});

test("the answers rise with the grey level unless the picture is inverted", () => {
  const settings = { brightness: 0.1, contrast: 2, gamma: 1.4 };
  const up = buildLut(settings);
  const down = buildLut({ ...settings, invert: true });
  for (let level = 1; level < 256; level++) {
    assert.ok(up[level] >= up[level - 1], `level ${level} of the plain table`);
    assert.ok(down[level] <= down[level - 1], `level ${level} of the inverted table`);
  }
});

// --------------------------------------------------------------------------- the pass over the pixels

test("applyLut changes the colour channels of every pixel and keeps its alpha", () => {
  const pixels = new Uint8ClampedArray([0, 128, 255, 77, 10, 20, 30, 255]);      // two RGBA pixels
  const result = new Uint8ClampedArray(pixels.length);

  applyLut(pixels, result, buildLut({ invert: true }));

  assert.deepEqual([...result], [255, 127, 0, 77, 245, 235, 225, 255]);
  assert.deepEqual([...pixels], [0, 128, 255, 77, 10, 20, 30, 255], "the source is left alone");
});

test("applyLut can work in place", () => {
  const pixels = new Uint8ClampedArray([0, 128, 255, 77]);
  applyLut(pixels, pixels, buildLut({ invert: true }));
  assert.deepEqual([...pixels], [255, 127, 0, 77]);
});

// --------------------------------------------------------------------------- the settings

test("the sliders have the ranges of the brief, and the defaults do nothing", () => {
  assert.deepEqual(
    [ADJUSTMENT_LIMITS.brightness.min, ADJUSTMENT_LIMITS.brightness.max, ADJUSTMENT_LIMITS.brightness.initial],
    [-0.5, 0.5, 0]);
  assert.deepEqual(
    [ADJUSTMENT_LIMITS.contrast.min, ADJUSTMENT_LIMITS.contrast.max, ADJUSTMENT_LIMITS.contrast.initial],
    [0.5, 3, 1]);
  assert.deepEqual(
    [ADJUSTMENT_LIMITS.gamma.min, ADJUSTMENT_LIMITS.gamma.max, ADJUSTMENT_LIMITS.gamma.initial],
    [0.5, 2.5, 1]);
  assert.deepEqual(NO_ADJUSTMENTS, { brightness: 0, contrast: 1, gamma: 1, invert: false });
  assert.equal(isIdentity(NO_ADJUSTMENTS), true);
});

test("isIdentity is false as soon as any one setting is moved", () => {
  assert.equal(isIdentity({ ...NO_ADJUSTMENTS, brightness: 0.05 }), false);
  assert.equal(isIdentity({ ...NO_ADJUSTMENTS, contrast: 1.05 }), false);
  assert.equal(isIdentity({ ...NO_ADJUSTMENTS, gamma: 0.95 }), false);
  assert.equal(isIdentity({ ...NO_ADJUSTMENTS, invert: true }), false);
});

test("normalizeAdjustments completes what is missing and holds what is out of range", () => {
  assert.deepEqual(normalizeAdjustments(undefined), NO_ADJUSTMENTS);
  assert.deepEqual(normalizeAdjustments({ contrast: 2 }), { brightness: 0, contrast: 2, gamma: 1, invert: false });
  assert.deepEqual(
    normalizeAdjustments({ brightness: 9, contrast: 0, gamma: 99, invert: true }),
    { brightness: 0.5, contrast: 0.5, gamma: 2.5, invert: true });
  assert.deepEqual(
    normalizeAdjustments({ brightness: -9, contrast: 40, gamma: -1 }),
    { brightness: -0.5, contrast: 3, gamma: 0.5, invert: false });
});

test("normalizeAdjustments does not trust what storage gives back", () => {
  // Anything can sit in localStorage: an older version's format, a hand edit, a different JSON value.
  for (const junk of [null, 42, "text", [], true]) {
    assert.deepEqual(normalizeAdjustments(junk), NO_ADJUSTMENTS, `for ${JSON.stringify(junk)}`);
  }
  assert.deepEqual(
    normalizeAdjustments({ brightness: "0.3", contrast: NaN, gamma: Infinity, invert: "yes", extra: 1 }),
    NO_ADJUSTMENTS);
});

test("normalizeAdjustments gives a new object, so the defaults cannot be changed by mistake", () => {
  const first = normalizeAdjustments({});
  first.contrast = 2;
  assert.equal(normalizeAdjustments({}).contrast, 1);
  assert.equal(NO_ADJUSTMENTS.contrast, 1);
  assert.throws(() => {
    NO_ADJUSTMENTS.contrast = 2;      // (a module is strict: writing to a frozen object throws)
  }, TypeError);
});
