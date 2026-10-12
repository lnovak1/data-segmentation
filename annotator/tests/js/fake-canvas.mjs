/**
 * A <canvas> with real pixels, for testing web/js/drawing.js in Node (which has no canvas).
 *
 * It does what the drawing layer asks of a canvas, with the same effect on the pixels, but none of
 * a browser's smoothing: a pixel is painted or it is not.
 *
 *  - `getImageData`, `putImageData` (both cut to the canvas, like a browser's), `clearRect`;
 *  - `drawImage` of another fake canvas, at a point, and scaled to a size if one is given (by the
 *    nearest pixel, as a browser does with smoothing off): its pixels that are not transparent are
 *    copied;
 *  - paths: `arc` then `fill` paints a disc; `moveTo`, `lineTo` then `stroke` paints a line with
 *    round ends, `lineWidth` wide (every pixel whose centre is within half of it of the line);
 *  - `globalCompositeOperation`: "source-over" paints the colour of `fillStyle` / `strokeStyle`
 *    (written "rgb(r, g, b)"), fully opaque; "destination-out" erases;
 *  - `toBlob(callback, type)` gives a Blob of JSON, `{width, height, pixels}`, read back with
 *    `readBlob`.
 *
 * Setting `width` or `height` clears the canvas, as in a browser. This file is not a test (its name
 * does not end in `.test.mjs`), so the test runner skips it.
 */

/** The red, green and blue of a CSS colour written "rgb(r, g, b)" or "rgba(r, g, b, a)". */
function parseColour(text) {
  const found = /rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/.exec(String(text));
  return found ? found.slice(1, 4).map(Number) : [0, 0, 0];
}

/** The distance from the point p to the segment from a to b. */
function distanceToSegment(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lengthSquared = dx * dx + dy * dy;
  const t = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

class FakeContext {
  constructor(canvas) {
    this.canvas = canvas;
    this.path = [];
    this.globalCompositeOperation = "source-over";
    this.globalAlpha = 1;
    this.fillStyle = "rgb(0, 0, 0)";
    this.strokeStyle = "rgb(0, 0, 0)";
    this.lineWidth = 1;
    this.lineCap = "butt";
    this.lineJoin = "miter";
    this.imageSmoothingEnabled = true;
  }

  // --- pixels

  getImageData(x, y, width, height) {
    const data = new Uint8ClampedArray(width * height * 4);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const from = this.canvas.indexOf(x + column, y + row);
        if (from !== -1) data.set(this.canvas.pixels.subarray(from, from + 4), (row * width + column) * 4);
      }
    }
    return { width, height, data };
  }

  putImageData(image, dx, dy) {
    for (let row = 0; row < image.height; row++) {
      for (let column = 0; column < image.width; column++) {
        const to = this.canvas.indexOf(dx + column, dy + row);
        const from = (row * image.width + column) * 4;
        if (to !== -1) this.canvas.pixels.set(image.data.subarray(from, from + 4), to);
      }
    }
  }

  clearRect(x, y, width, height) {
    for (let row = y; row < y + height; row++) {
      for (let column = x; column < x + width; column++) {
        const at = this.canvas.indexOf(column, row);
        if (at !== -1) this.canvas.pixels.fill(0, at, at + 4);
      }
    }
  }

  drawImage(source, dx, dy, dw = source.width, dh = source.height) {
    // Scaled to dw x dh when asked, by the nearest pixel (as with imageSmoothingEnabled = false): the
    // pixel (column, row) of the target takes the source pixel under its centre.
    for (let row = 0; row < dh; row++) {
      for (let column = 0; column < dw; column++) {
        const sourceColumn = Math.floor(((column + 0.5) * source.width) / dw);
        const sourceRow = Math.floor(((row + 0.5) * source.height) / dh);
        const from = (sourceRow * source.width + sourceColumn) * 4;
        const to = this.canvas.indexOf(dx + column, dy + row);
        if (to !== -1 && source.pixels[from + 3] > 0) this.canvas.pixels.set(source.pixels.subarray(from, from + 4), to);
      }
    }
  }

  // --- paths

  beginPath() {
    this.path = [];
  }

  moveTo(x, y) {
    this.path.push({ kind: "move", x, y });
  }

  lineTo(x, y) {
    this.path.push({ kind: "line", x, y });
  }

  arc(x, y, radius) {
    this.path.push({ kind: "arc", x, y, radius });
  }

  closePath() {}

  setLineDash() {}

  save() {}

  restore() {}

  fill() {
    for (const part of this.path.filter((p) => p.kind === "arc")) {
      this.#paint(part.x - part.radius, part.y - part.radius, part.x + part.radius, part.y + part.radius,
        (p) => Math.hypot(p.x - part.x, p.y - part.y) <= part.radius, this.fillStyle);
    }
  }

  stroke() {
    const radius = this.lineWidth / 2;
    let last = null;
    for (const part of this.path) {
      if (part.kind === "line" && last !== null) {
        const a = last;
        const b = part;
        this.#paint(Math.min(a.x, b.x) - radius, Math.min(a.y, b.y) - radius, Math.max(a.x, b.x) + radius,
          Math.max(a.y, b.y) + radius, (p) => distanceToSegment(p, a, b) <= radius, this.strokeStyle);
      }
      last = part;
    }
  }

  /** Paint (or erase) every pixel of the box whose centre passes `inside`. */
  #paint(left, top, right, bottom, inside, style) {
    const [red, green, blue] = parseColour(style);
    const erase = this.globalCompositeOperation === "destination-out";
    for (let y = Math.floor(top); y <= Math.ceil(bottom); y++) {
      for (let x = Math.floor(left); x <= Math.ceil(right); x++) {
        const at = this.canvas.indexOf(x, y);
        if (at === -1 || !inside({ x: x + 0.5, y: y + 0.5 })) continue;
        this.canvas.pixels.set(erase ? [0, 0, 0, 0] : [red, green, blue, 255], at);
      }
    }
  }
}

export class FakeCanvas {
  #width;
  #height;

  constructor(width = 300, height = 150) {      // a browser's canvas starts at 300 x 150
    this.#width = width;
    this.#height = height;
    this.pixels = new Uint8ClampedArray(width * height * 4);
    this.context = null;
  }

  get width() {
    return this.#width;
  }

  set width(value) {
    this.#width = value;
    this.pixels = new Uint8ClampedArray(this.#width * this.#height * 4);
  }

  get height() {
    return this.#height;
  }

  set height(value) {
    this.#height = value;
    this.pixels = new Uint8ClampedArray(this.#width * this.#height * 4);
  }

  getContext() {
    this.context ??= new FakeContext(this);
    return this.context;
  }

  /** Where the pixel (x, y) starts in `pixels`, or -1 if it is not on the canvas. */
  indexOf(x, y) {
    if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= this.#width || y >= this.#height) return -1;
    return (y * this.#width + x) * 4;
  }

  /** The alpha of the pixel (x, y): 0 for a pixel that is not on the canvas. */
  alphaAt(x, y) {
    const at = this.indexOf(x, y);
    return at === -1 ? 0 : this.pixels[at + 3];
  }

  toBlob(callback, type) {
    const body = JSON.stringify({ width: this.#width, height: this.#height, pixels: [...this.pixels] });
    queueMicrotask(() => callback(new Blob([body], { type })));
  }
}

/** The picture in a Blob that `FakeCanvas.toBlob` made: `{width, height, pixels}`. */
export async function readBlob(blob) {
  const { width, height, pixels } = JSON.parse(await blob.text());
  return { width, height, pixels: Uint8ClampedArray.from(pixels) };
}

/**
 * Make `document.createElement("canvas")` give fake canvases, as the drawing layer needs, and give
 * `document` what the drawing session uses of it: `visibilityState` and its listeners. A test can
 * change `document.visibilityState` and call `document.fire("visibilitychange")`.
 *
 * @param {(name: string, value: unknown) => () => void} setGlobal from helpers.mjs
 * @returns {() => void} puts back what was there
 */
export function fakeDocument(setGlobal) {
  const listeners = new Map();
  return setGlobal("document", {
    visibilityState: "visible",
    createElement(tag) {
      if (tag !== "canvas") throw new Error(`the fake document makes canvases only, not <${tag}>`);
      return new FakeCanvas();
    },
    addEventListener(type, handler) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(handler);
    },
    removeEventListener(type, handler) {
      listeners.get(type)?.delete(handler);
    },
    fire(type) {
      for (const handler of [...(listeners.get(type) ?? [])]) handler({ type });
    },
    listenerCount: () => [...listeners.values()].reduce((sum, set) => sum + set.size, 0),
  });
}
