/**
 * saved-layer.js: the saved annotations of an image, drawn over the picture in their labels' colours.
 *
 * The server keeps each annotation's mask as a small black-and-white PNG, cut to the annotation's
 * tight box (`bbox`) and in the pixels of the **original** file (annotator/annotator/domain/masks.py;
 * the PNG itself is made by annotator/annotator/infrastructure/png_codec.py). It sends it at
 * `GET .../annotations/{a}/mask.png`. A `SavedLayer` fetches the mask of each annotation of the
 * image once, and makes it into a small picture ready to draw:
 *
 *  1. it is scaled to the **display image** (geometry.js `bboxToDisplay`: `bbox × display_scale`;
 *     with a scale of 1, the size of the mask itself), without smoothing, so a pixel stays a pixel;
 *  2. it is **tinted**: every white pixel becomes the label's colour, opaque, and every black one
 *     transparent (raster.js `binarize`), so the X-ray shows through around the lesion.
 *
 * That picture is kept, with which of its pixels are painted (for the Pencil's taps,
 * hit-test.js), until the annotation changes: the cache is keyed by `annotation_id` and `version`,
 * and every change to an annotation (a new drawing, a new label) raises its version. Until the
 * new version's picture is in, the old one stays on the screen, so the annotation never blinks out.
 *
 * **Drawing** (`render`) is the viewer's overlay (viewer.js `setOverlayRenderer`), under the drawing
 * of the Pencil: each picture is drawn at **45 %** opacity. While one annotation is selected, it
 * keeps that tint and the others drop to **35 %** of it, so the selected one stands out. A hidden
 * annotation is not drawn, nor the one being drawn again (the drawing layer shows that one). Where
 * annotations overlap, the smaller ones are drawn last, on top, as the export gives them the pixels.
 *
 * **Nothing is redone on every frame.** The viewer draws a frame only when something changed (a
 * pan, a zoom, a stroke), and then this layer only puts its ready-made pictures on it. When what
 * the layer shows changes (a mask came in, the selection, the hidden ones), it says so with
 * `onChange`, and the image screen asks the viewer for one new frame.
 *
 * Like the other plain modules of the page, this one touches the browser (`document`,
 * `createImageBitmap`) only inside its methods, so that Node can test it (tests/js/saved-layer.test.mjs).
 */

import { bboxToDisplay } from "./geometry.js";
import { annotationAt } from "./hit-test.js";
import { binarize } from "./raster.js";

/** How opaque a saved annotation's colour is over the picture. */
export const SAVED_OPACITY = 0.45;

/** While one annotation is selected, the others are shown at this share of `SAVED_OPACITY`. */
export const FADED_OPACITY = 0.35;

/** The colour for a label colour that cannot be read: magenta, which no X-ray has. */
const UNREADABLE_COLOR = Object.freeze([255, 0, 255]);

/**
 * The red, green and blue of a label colour as the server writes it, "#e6194b".
 *
 * @param {unknown} text
 * @returns {[number, number, number]} each 0-255; magenta for anything else, so that a damaged
 *   colour still shows (black would vanish into the X-ray)
 */
export function parseColor(text) {
  const found = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(String(text ?? ""));
  if (found === null) return [...UNREADABLE_COLOR];
  return found.slice(1, 4).map((hex) => Number.parseInt(hex, 16));
}

/** A new canvas of the given size. */
function makeCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/** Give back the memory of a picture's canvas (iOS keeps a canvas that is only forgotten). */
function release(picture) {
  if (picture === null) return;
  picture.canvas.width = 0;
  picture.canvas.height = 0;
}

/**
 * Make the picture of a mask: scaled to the display image, tinted with the label's colour.
 *
 * @param {CanvasImageSource & {width: number, height: number}} bitmap the server's mask, decoded
 * @param {{bbox: number[], color: string}} annotation
 * @param {number} scale the image's `display_scale`
 * @returns {{canvas: HTMLCanvasElement, x0: number, y0: number, width: number, height: number,
 *   inside: Uint8Array}} the canvas and where it goes on the display image, and 1 in `inside` for
 *   each painted pixel
 */
function tint(bitmap, annotation, scale) {
  const { x0, y0, x1, y1 } = bboxToDisplay(annotation.bbox, scale);
  const width = x1 - x0;
  const height = y1 - y0;
  const canvas = makeCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bitmap, 0, 0, width, height);
  const image = ctx.getImageData(0, 0, width, height);
  binarize(image.data, parseColor(annotation.color));      // white: the colour, opaque; black: nothing
  const inside = new Uint8Array(width * height);
  for (let i = 0; i < inside.length; i++) inside[i] = image.data[i * 4 + 3] === 255 ? 1 : 0;
  ctx.putImageData(image, 0, 0);
  return { canvas, x0, y0, width, height, inside };
}

export class SavedLayer {
  #fetchMask;
  #scale;
  #onChange;
  #entries = new Map();   // annotation_id -> {key, annotation, picture, previous, failed, ready}
  #order = [];            // the ids in drawing order: the biggest first, the smallest last (on top)
  #selected = null;
  #editing = null;
  #hidden = new Set();
  #destroyed = false;

  /**
   * @param {object} options
   * @param {(annotation: object) => Promise<Blob>} options.fetchMask the PNG of an annotation's mask
   *   (the image screen asks `GET .../annotations/{a}/mask.png`)
   * @param {number} [options.scale] the image's `display_scale`
   * @param {() => void} [options.onChange] what is shown changed: draw a new frame
   */
  constructor({ fetchMask, scale = 1, onChange = () => {} }) {
    this.#fetchMask = fetchMask;
    this.#scale = scale;
    this.#onChange = onChange;
  }

  /**
   * The annotations of the image, as the server lists them (`GET .../images/{i}`, deleted ones left
   * out). A mask is fetched for each one that is new, or has a new version, or failed to come
   * before; the ones no longer listed are let go.
   *
   * @param {{annotation_id: number, version: number, bbox: number[], area: number, color: string}[]} annotations
   */
  setAnnotations(annotations) {
    const listed = new Set();
    for (const annotation of annotations) {
      const id = annotation.annotation_id;
      listed.add(id);
      const key = `${id}:${annotation.version}`;
      const entry = this.#entries.get(id);
      if (entry !== undefined && entry.key === key && !entry.failed) {
        entry.annotation = annotation;
      } else {
        this.#entries.set(id, this.#load(annotation, key, entry));
      }
    }
    for (const [id, entry] of this.#entries) {
      if (listed.has(id)) continue;
      release(entry.picture);
      release(entry.previous);
      this.#entries.delete(id);
      this.#hidden.delete(id);
    }
    // Biggest first; for the same area the higher number first, so that the lower one (which wins
    // the pixel in the export) is drawn after it, on top.
    this.#order = [...this.#entries.values()]
      .sort((a, b) => b.annotation.area - a.annotation.area || b.annotation.annotation_id - a.annotation.annotation_id)
      .map((entry) => entry.annotation.annotation_id);
    this.#onChange();
  }

  /** Select an annotation (the others fade), or none with null. */
  select(id) {
    if (id === this.#selected) return;
    this.#selected = id;
    this.#onChange();
  }

  /** Hide an annotation (it is not drawn and cannot be tapped), or show it again. */
  setHidden(id, hidden) {
    if (hidden === this.#hidden.has(id)) return;
    if (hidden) this.#hidden.add(id);
    else this.#hidden.delete(id);
    this.#onChange();
  }

  /** @returns {boolean} whether the annotation is hidden */
  isHidden(id) {
    return this.#hidden.has(id);
  }

  /** The annotation being drawn again ("Edit drawing"), which the drawing layer shows; null for none. */
  setEditing(id) {
    if (id === this.#editing) return;
    this.#editing = id;
    this.#onChange();
  }

  /**
   * The annotation under a point of the display image (hit-test.js `annotationAt`): among those
   * shown whose picture is in, the one painted there; the smallest where they overlap.
   *
   * @returns {number | null} its `annotation_id`
   */
  annotationAt(x, y) {
    const masks = [];
    for (const entry of this.#entries.values()) {
      const picture = this.#shownPicture(entry);
      if (picture !== null) masks.push({ id: entry.annotation.annotation_id, area: entry.annotation.area, ...picture });
    }
    return annotationAt(masks, x, y);
  }

  /**
   * Wait until the mask of the annotation's current version is in (or failed to come). Never
   * rejects.
   *
   * @returns {Promise<void>}
   */
  whenReady(id) {
    return this.#entries.get(id)?.ready ?? Promise.resolve();
  }

  /**
   * Draw the annotations: the viewer's overlay, with `ctx` in display-image pixels.
   *
   * @param {CanvasRenderingContext2D} ctx
   */
  render(ctx) {
    for (const id of this.#order) {
      const entry = this.#entries.get(id);
      const picture = entry === undefined ? null : this.#shownPicture(entry);
      if (picture === null) continue;
      const faded = this.#selected !== null && this.#selected !== id;
      ctx.globalAlpha = SAVED_OPACITY * (faded ? FADED_OPACITY : 1);
      ctx.drawImage(picture.canvas, picture.x0, picture.y0);
    }
    ctx.globalAlpha = 1;
  }

  /** Let go of every picture. A mask that arrives afterwards is let go too. */
  destroy() {
    this.#destroyed = true;
    for (const entry of this.#entries.values()) {
      release(entry.picture);
      release(entry.previous);
    }
    this.#entries.clear();
    this.#order = [];
  }

  /** The picture to show and tap for an entry: none while hidden or being drawn again. */
  #shownPicture(entry) {
    const id = entry.annotation.annotation_id;
    if (this.#hidden.has(id) || id === this.#editing) return null;
    return entry.picture ?? entry.previous;
  }

  /**
   * Start fetching the mask of an annotation's version. The picture of the version before, if any,
   * is kept (`previous`) and shown until the new one is in.
   */
  #load(annotation, key, before) {
    const entry = {
      key,
      annotation,
      picture: null,
      previous: before?.picture ?? before?.previous ?? null,
      failed: false,
      ready: null,
    };
    if (before?.picture && before.previous) release(before.previous);
    const id = annotation.annotation_id;
    const current = () => !this.#destroyed && this.#entries.get(id) === entry;
    entry.ready = this.#picture(annotation).then(
      (picture) => {
        if (!current()) {
          release(picture);
          return;
        }
        entry.picture = picture;
        release(entry.previous);
        entry.previous = null;
        this.#onChange();
      },
      (error) => {
        if (!current()) return;
        console.warn(`The mask of annotation ${id} could not be shown.`, error);
        entry.failed = true;      // the next setAnnotations asks again
        release(entry.previous);  // the version before is not what the server has: not shown either
        entry.previous = null;
        this.#onChange();
      },
    );
    return entry;
  }

  /** Fetch, decode and tint the mask of an annotation. */
  async #picture(annotation) {
    const blob = await this.#fetchMask(annotation);
    const bitmap = await createImageBitmap(blob);
    try {
      return tint(bitmap, annotation, this.#scale);
    } finally {
      bitmap.close?.();
    }
  }
}
