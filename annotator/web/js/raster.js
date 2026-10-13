/**
 * raster.js: the pixel maths of the drawing.
 *
 * A *mask* is the set of pixels that belong to an annotation. On the iPad it lives on a canvas as
 * the alpha (the opacity) of each pixel, and this file holds the arithmetic about it that needs no
 * canvas, so that Node can test it (tests/js/raster.test.mjs):
 *
 *  - `rasterizePolygon`: which pixels a closed outline (the lasso) encloses;
 *  - `maskBBox`: the smallest box that holds every drawn pixel (the crop that is saved);
 *  - `strokeWidth`: how wide the brush is for a given Pencil pressure;
 *  - `binarize`: making every pixel either drawn or empty, nothing in between;
 *  - `coveringRect`, `clipRect`, `unionRect`: the rectangles of pixels that a stroke touched.
 *
 * **Rectangles** are `{x0, y0, x1, y1}` in pixels, with `x1` and `y1` *not* included: the box
 * holds the columns x0 ... x1 - 1 and the rows y0 ... y1 - 1, so it is `x1 - x0` pixels wide. The
 * server writes its boxes the same way (the `X-Bbox` of a mask; see `BBox` in
 * annotator/annotator/domain/geometry.py).
 *
 * **Drawn** means an alpha of 128 or more, half way up the 0-255 scale. The server reads the
 * uploaded masks with the same rule, so a stroke the iPad calls empty is empty for the server too.
 */

/** A pixel counts as drawn from this alpha up (and, in `binarize`, from this brightness up). */
export const DRAWN = 128;

// --------------------------------------------------------------------------- the lasso

/**
 * The pixels that a closed outline encloses, by the **nonzero winding rule**.
 *
 * The answer covers a rectangle of the image, the *region*: `w` pixels wide and `h` high, its
 * top-left pixel at (x0, y0). The value for the image pixel (x, y) is at index
 * `(y - y0) * w + (x - x0)`: 1 inside the outline, 0 outside.
 *
 * A pixel is inside when its **centre**, the point (x + 0.5, y + 0.5), is. So a pixel half covered
 * by the outline is in or out depending on which side its middle falls, and a 10 x 10 square from
 * (0, 0) to (10, 10) fills exactly 100 pixels.
 *
 * *Nonzero winding*: a point is inside when the outline goes round it, however many times and in
 * whichever direction. That is what someone who circles a lesion with the Pencil means: a lasso
 * that runs on past where it began, or goes round twice, still fills everything it went round. (The
 * other usual rule, *even-odd*, counts only whether the outline is crossed an odd number of times,
 * so it would leave a hole wherever the lasso went round twice.)
 *
 * How it is done, a row at a time (a *scanline* fill): find where the outline crosses the
 * horizontal line through the centres of the row, and whether it crosses going down (+1) or up
 * (-1); sort those crossings from left to right and add them up along the row. The running total is
 * how many times the outline winds round the points of the row between one crossing and the next,
 * and wherever it is not 0, the pixels are filled.
 *
 * @param {{x: number, y: number}[]} points the outline, in image pixels; the last point is joined
 *   back to the first. Fewer than three points enclose nothing.
 * @param {number} x0 the region's left column
 * @param {number} y0 the region's top row
 * @param {number} w the region's width
 * @param {number} h the region's height
 * @returns {Uint8Array} w * h values, 1 inside, 0 outside, row after row
 */
export function rasterizePolygon(points, x0, y0, w, h) {
  const inside = new Uint8Array(w * h);
  const count = points.length;
  if (count < 3) return inside;

  const crossings = [];      // {x, turn}: where the outline crosses the row, and which way
  for (let row = 0; row < h; row++) {
    const y = y0 + row + 0.5;      // the line through the centres of this row

    crossings.length = 0;
    for (let i = 0, j = count - 1; i < count; j = i++) {
      const a = points[j];
      const b = points[i];
      // The edge from a to b crosses the line when one end is on or above it and the other below.
      // ("On or above" on one side only, so that a corner exactly on the line is counted once, and
      // a flat edge, both ends on one side, never: it would divide by zero below.)
      if ((a.y <= y) !== (b.y <= y)) {
        crossings.push({ x: a.x + ((y - a.y) * (b.x - a.x)) / (b.y - a.y), turn: b.y > a.y ? 1 : -1 });
      }
    }
    crossings.sort((left, right) => left.x - right.x);

    const start = row * w;
    let winding = 0;
    for (let k = 0; k + 1 < crossings.length; k++) {
      winding += crossings[k].turn;
      if (winding === 0) continue;
      // The pixels whose centre x0 + col + 0.5 lies from this crossing up to (not including) the next.
      const from = Math.max(0, Math.ceil(crossings[k].x - x0 - 0.5));
      const to = Math.min(w, Math.ceil(crossings[k + 1].x - x0 - 0.5));
      if (to > from) inside.fill(1, start + from, start + to);
    }
  }
  return inside;
}

// --------------------------------------------------------------------------- what is drawn

/**
 * The smallest box that holds every drawn pixel.
 *
 * `alpha` can be given in either of the two forms a page has at hand: one alpha value per pixel
 * (`w * h` values), or the red-green-blue-alpha bytes of a canvas's `ImageData.data` (`4 * w * h`
 * values, of which every fourth is the alpha). Only the alpha counts; the colour is not looked at.
 *
 * @param {Uint8ClampedArray | Uint8Array} alpha row after row, from the top-left pixel
 * @param {number} w width in pixels
 * @param {number} h height in pixels
 * @param {number} [threshold] a pixel is drawn when its alpha is this much or more
 * @returns {{x0: number, y0: number, x1: number, y1: number} | null} with x1 and y1 not included;
 *   null when no pixel is drawn
 * @throws {RangeError} when `alpha` has neither `w * h` nor `4 * w * h` values
 */
export function maskBBox(alpha, w, h, threshold = DRAWN) {
  let stride;
  if (alpha.length === w * h) stride = 1;
  else if (alpha.length === 4 * w * h) stride = 4;
  else throw new RangeError(`a picture of ${w} x ${h} has ${w * h} pixels, not ${alpha.length} values`);
  const offset = stride - 1;      // the alpha of an RGBA pixel is its fourth byte

  let x0 = w;
  let y0 = h;
  let x1 = 0;
  let y1 = 0;
  for (let y = 0; y < h; y++) {
    let first = -1;
    let last = -1;
    for (let x = 0, i = y * w * stride + offset; x < w; x++, i += stride) {
      if (alpha[i] >= threshold) {
        if (first === -1) first = x;
        last = x;
      }
    }
    if (first === -1) continue;
    if (y0 === h) y0 = y;
    y1 = y + 1;
    x0 = Math.min(x0, first);
    x1 = Math.max(x1, last + 1);
  }
  return y1 === 0 ? null : { x0, y0, x1, y1 };
}

/**
 * Make every pixel of an RGBA picture either drawn or empty, in place: a pixel that counts as drawn
 * becomes `color`, fully opaque, and any other becomes fully transparent (0, 0, 0, 0).
 *
 * A pixel counts as drawn when it is **opaque enough** (alpha 128 or more) **and bright enough**
 * (its brightest channel 128 or more). That one rule reads both kinds of mask the page meets:
 *
 *  - its own (drawing.js, and the drafts made from it): coloured where drawn, transparent elsewhere,
 *    with partly transparent edges where the brush was smoothed;
 *  - the server's masks (annotator/annotator/infrastructure/png_codec.py): opaque, white where
 *    drawn, black elsewhere.
 *
 * @param {Uint8ClampedArray} rgba red, green, blue and alpha of each pixel (an `ImageData.data`)
 * @param {[number, number, number]} color red, green, blue (0-255) for the drawn pixels
 * @param {number} [threshold]
 */
export function binarize(rgba, color, threshold = DRAWN) {
  const [red, green, blue] = color;
  for (let i = 0; i < rgba.length; i += 4) {
    const drawn = rgba[i + 3] >= threshold && Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) >= threshold;
    rgba[i] = drawn ? red : 0;
    rgba[i + 1] = drawn ? green : 0;
    rgba[i + 2] = drawn ? blue : 0;
    rgba[i + 3] = drawn ? 255 : 0;
  }
}

// --------------------------------------------------------------------------- the brush

/**
 * How wide the brush is, in image pixels, for a pressure of the Pencil.
 *
 * width = base x (0.3 + 0.7 x p): from 30 % of the base size at the lightest touch to the full
 * base size at the hardest, where p is the pressure (0 to 1). A pointer that reports no pressure
 * (0, or nothing) is taken at the middle one, 0.5: that is a mouse, or a Pencil whose pressure did
 * not come through.
 *
 * (It is computed as base x (3 + 7 x p) / 10, which is the same number on paper. In the computer
 * it is not quite: 0.3 + 0.35 is 0.6499999999999999 in floating point, because neither 0.3 nor
 * 0.35 can be written exactly in binary, while 3 + 3.5 is exactly 6.5.)
 *
 * @param {number} base the size chosen with the slider, in image pixels
 * @param {number | undefined} pressure `PointerEvent.pressure`
 * @returns {number}
 */
export function strokeWidth(base, pressure) {
  const p = pressure > 0 ? pressure : 0.5;      // (false for 0, undefined and NaN alike)
  return (base * (3 + 7 * p)) / 10;
}

// --------------------------------------------------------------------------- rectangles

/**
 * The smallest rectangle of whole pixels that covers some points, each grown by `margin` on every
 * side (for a brush stroke: the half width of the line, plus a pixel for the smoothed edge).
 *
 * @param {{x: number, y: number}[]} points
 * @param {number} [margin]
 * @returns {{x0: number, y0: number, x1: number, y1: number} | null} null for no points
 */
export function coveringRect(points, margin = 0) {
  if (points.length === 0) return null;
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  for (const { x, y } of points) {
    left = Math.min(left, x);
    top = Math.min(top, y);
    right = Math.max(right, x);
    bottom = Math.max(bottom, y);
  }
  return {
    x0: Math.floor(left - margin),
    y0: Math.floor(top - margin),
    x1: Math.ceil(right + margin),
    y1: Math.ceil(bottom + margin),
  };
}

/**
 * The part of a rectangle that lies on a picture of `width` x `height` pixels.
 *
 * @param {{x0: number, y0: number, x1: number, y1: number}} rect
 * @param {number} width
 * @param {number} height
 * @returns {{x0: number, y0: number, x1: number, y1: number} | null} null when no pixel of it is on the picture
 */
export function clipRect(rect, width, height) {
  const x0 = Math.max(0, rect.x0);
  const y0 = Math.max(0, rect.y0);
  const x1 = Math.min(width, rect.x1);
  const y1 = Math.min(height, rect.y1);
  return x1 > x0 && y1 > y0 ? { x0, y0, x1, y1 } : null;
}

/**
 * The smallest rectangle that holds both. Either may be null (no rectangle), and then the answer
 * is the other one.
 *
 * @param {{x0: number, y0: number, x1: number, y1: number} | null} a
 * @param {{x0: number, y0: number, x1: number, y1: number} | null} b
 * @returns {{x0: number, y0: number, x1: number, y1: number} | null}
 */
export function unionRect(a, b) {
  if (a === null) return b;
  if (b === null) return a;
  return {
    x0: Math.min(a.x0, b.x0),
    y0: Math.min(a.y0, b.y0),
    x1: Math.max(a.x1, b.x1),
    y1: Math.max(a.y1, b.y1),
  };
}
