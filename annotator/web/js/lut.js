/**
 * lut.js: brightness, contrast, gamma and invert, as a table of 256 numbers.
 *
 * An X-ray often hides what matters in grey levels that are close together. The expert slides
 * brightness, contrast and gamma until the lesion stands out, and can invert the picture (white
 * for dark). These four settings are *adjustments*, and they only change how the picture is
 * *shown*: the file on the server, and the masks drawn on it, are never touched.
 *
 * **The look-up table.** Every one of these changes depends on a pixel's grey level alone, so
 * instead of working out the formula for each of the millions of pixels, `buildLut` works it out
 * once for each of the 256 possible levels and keeps the answers in a table (a LUT, "look-up
 * table"). Adjusting the picture is then one pass over the pixels, each answered by the table:
 * `applyLut`. Changing a slider builds a new table (cheap) and repeats the pass (a few
 * milliseconds per megapixel).
 *
 * This module is plain numbers and typed arrays: it needs no browser, so Node tests it
 * (tests/js/lut.test.mjs).
 */

/**
 * What the sliders can do, and the value at which a slider does nothing.
 *
 * `step` is how finely a slider moves. The ranges are wide on purpose: the expert looks for the
 * setting that shows the lesion, and may need to go far.
 */
export const ADJUSTMENT_LIMITS = Object.freeze({
  brightness: Object.freeze({ min: -0.5, max: 0.5, step: 0.01, initial: 0 }),
  contrast: Object.freeze({ min: 0.5, max: 3, step: 0.05, initial: 1 }),
  gamma: Object.freeze({ min: 0.5, max: 2.5, step: 0.05, initial: 1 }),
});

/** The adjustments that change nothing. Frozen: take a copy with `{...NO_ADJUSTMENTS}` to change one. */
export const NO_ADJUSTMENTS = Object.freeze({ brightness: 0, contrast: 1, gamma: 1, invert: false });

/**
 * Make a complete, valid set of adjustments out of whatever was given.
 *
 * The adjustments are remembered in localStorage, where anything can be found: nothing, text from
 * an earlier version of the page, a value somebody edited by hand. This turns all of that into
 * something safe to use: a missing, wrongly typed or non-finite setting becomes its neutral value,
 * one that is out of range is held at the nearest end of the range, and unknown keys are dropped.
 *
 * @param {unknown} value for example the parsed JSON from storage
 * @returns {{brightness: number, contrast: number, gamma: number, invert: boolean}} a new object
 */
export function normalizeAdjustments(value) {
  const given = value !== null && typeof value === "object" ? value : {};
  const result = {};
  for (const [name, { min, max, initial }] of Object.entries(ADJUSTMENT_LIMITS)) {
    const number = given[name];
    result[name] = typeof number === "number" && Number.isFinite(number)
      ? Math.min(Math.max(number, min), max)
      : initial;
  }
  result.invert = given.invert === true;
  return result;
}

/**
 * Whether the adjustments change nothing, so the picture can be drawn as it is, with no pass over
 * its pixels. The comparison has a tiny tolerance because decimal numbers that went through
 * arithmetic or text are not exact (0.1 + 0.2 is not 0.3).
 *
 * @param {{brightness?: number, contrast?: number, gamma?: number, invert?: boolean}} adjustments
 * @returns {boolean}
 */
export function isIdentity({ brightness = 0, contrast = 1, gamma = 1, invert = false }) {
  const near = (value, neutral) => Math.abs(value - neutral) < 1e-9;
  return near(brightness, 0) && near(contrast, 1) && near(gamma, 1) && !invert;
}

/**
 * The table that says what each grey level becomes.
 *
 * For each level `i` from 0 to 255, in this order:
 *
 *  1. `v = i / 255`: the level as a number from 0 (black) to 1 (white);
 *  2. if `invert`, `v = 1 - v`;
 *  3. `v = clamp((v - 0.5) * contrast + 0.5 + brightness, 0, 1)`: contrast stretches the levels
 *     away from the middle grey (below 1 it squeezes them towards it), brightness slides them all
 *     up or down, and what falls outside black..white is held at the edge;
 *  4. `v = v ** (1 / gamma)`: gamma above 1 lifts the mid-tones (shows more of the dark detail),
 *     below 1 darkens them, and black and white stay where they are;
 *  5. the answer is `round(255 * v)`.
 *
 * @param {object} [adjustments]
 * @param {number} [adjustments.brightness] -0.5..0.5; 0 changes nothing
 * @param {number} [adjustments.contrast] 0.5..3; 1 changes nothing
 * @param {number} [adjustments.gamma] 0.5..2.5; 1 changes nothing
 * @param {boolean} [adjustments.invert]
 * @returns {Uint8Array} 256 numbers: the new level for each old level
 */
export function buildLut({ brightness = 0, contrast = 1, gamma = 1, invert = false } = {}) {
  const lut = new Uint8Array(256);
  for (let level = 0; level < 256; level++) {
    let v = level / 255;
    if (invert) v = 1 - v;
    v = Math.min(Math.max((v - 0.5) * contrast + 0.5 + brightness, 0), 1);
    v = v ** (1 / gamma);
    lut[level] = Math.round(255 * v);
  }
  return lut;
}

/**
 * Adjust a picture: one pass over its pixels, each colour channel answered by the table.
 *
 * Pixels are stored four numbers at a time, red, green, blue and alpha (see-through-ness), as
 * `ImageData.data` of a canvas has them. The alpha is copied unchanged. `source` and `target` may
 * be the same array.
 *
 * @param {Uint8ClampedArray} source the pixels to read
 * @param {Uint8ClampedArray} target where the adjusted pixels go; as long as `source`
 * @param {Uint8Array} lut from `buildLut`
 */
export function applyLut(source, target, lut) {
  for (let i = 0; i < source.length; i += 4) {
    target[i] = lut[source[i]];
    target[i + 1] = lut[source[i + 1]];
    target[i + 2] = lut[source[i + 2]];
    target[i + 3] = source[i + 3];
  }
}
