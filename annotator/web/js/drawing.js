/**
 * drawing.js: the layer the Pencil draws on. Brush, lasso and eraser, with undo and redo.
 *
 * A `DrawingLayer` holds the annotation being drawn as a canvas exactly the size of the display
 * image (the picture the iPad shows, see viewer.js), one canvas pixel for each picture pixel. A
 * pixel belongs to the annotation when it is painted: opaque in the drawing's colour. Transparent
 * means "not drawn". The Viewer shows the layer over the X-ray (its *overlay*, `render` below),
 * see-through, so that the lesion stays visible under the paint.
 *
 * Because the canvas covers the picture and nothing more, whatever the Pencil does beyond the
 * edge of the picture falls off the canvas and is lost: a stroke is cut at the edge by itself.
 *
 * **The tools**
 *
 *  - **brush**: a line with round ends, whose width follows the Pencil's pressure (raster.js
 *    `strokeWidth`: 30 % of the size chosen at the lightest touch, all of it at the hardest).
 *  - **eraser**: the same line, but it *removes* paint (`globalCompositeOperation =
 *    "destination-out"`: what is drawn takes away the opacity of what is under it).
 *  - **lasso**: the Pencil draws an outline, shown as a line while it is drawn; when it lifts,
 *    every pixel inside is filled (raster.js `rasterizePolygon`), and the outline is closed by a
 *    straight line from the last point back to the first.
 *
 * **The Pencil's points.** The browser reports a move of the Pencil about once for each frame of
 * the screen, but the Pencil is measured more often (240 times a second): the points in between
 * come with each event (`event.getCoalescedEvents()`), and the brush passes through all of them,
 * so that a quick curve stays a curve. They are in page coordinates; `options.toImage` turns them
 * into picture points (`viewer.clientToImage`). A browser without them gives only the event's own
 * point.
 *
 * **Undo and redo** keep up to 50 changes (a stroke, a lasso, an erasing), and no more than 256 MB of
 * pixels in all; past either limit the oldest changes are forgotten first. For each change, only
 * the rectangle of pixels that it touched is kept (the *dirty rectangle*), as it was on the other
 * side of the change: before it, while the change can be undone; after it, once it has been undone.
 * Undo and redo both just swap that rectangle with what is on the canvas. To have the "before" of
 * a stroke whose extent is known only when it ends, the layer keeps a second canvas, `#committed`:
 * the drawing as it stood after the last finished change.
 *
 * **What it is told.** The layer paints whatever it is told to; deciding *whether* to paint is the
 * image screen's, through the mode machine (modes.js): a stroke begins (`pointerDown`) only when the
 * machine says "paint", which it does in drawing mode only, and the moves are passed on in drawing
 * mode only. A lift (`pointerUp`) only ends the stroke that is open, if any. `options.onChange` is
 * called whenever a change is finished (a stroke ends, undo, redo), which is when the screen saves
 * a draft (autosave.js).
 *
 * Like the other plain modules of the page, this one touches the browser (`document`) only inside
 * its methods, never when it is loaded, so that Node can test it (tests/js/drawing.test.mjs).
 */

import { binarize, clipRect, coveringRect, maskBBox, rasterizePolygon, strokeWidth, unionRect } from "./raster.js";

/**
 * The colour of the drawing (red, green, blue): a light cyan, which no grey of an X-ray is, so that
 * the paint stands out on dark and light parts alike. It must stay a *bright* colour (a channel of
 * 128 or more): raster.js `binarize` reads a pixel as drawn only if it is bright enough.
 */
export const DRAWING_COLOR = Object.freeze([0, 220, 255]);

/** How opaque the drawing is shown over the picture: enough to see, little enough to see through. */
export const DRAWING_OPACITY = 0.45;

/** How many changes can be undone... */
export const HISTORY_LIMIT = 50;

/**
 * ...and how many bytes of pixels the changes kept for undo and redo may take together: 256 MB. A
 * change over the whole of a CariesXrays picture keeps about 13.6 MB (2648 x 1280 pixels of 4
 * bytes), so 50 of them could reach 680 MB, more than an iPad lets a Safari tab have.
 */
export const HISTORY_BYTES = 256 * 1024 * 1024;

/** The tools. */
export const TOOLS = Object.freeze(["brush", "lasso", "eraser"]);

/** The colour in the form a canvas takes it. */
const COLOR_CSS = `rgb(${DRAWING_COLOR.join(", ")})`;

/** The saved crop is white where drawn (the server reads its alpha; white makes it a plain mask to look at). */
const WHITE = [255, 255, 255];

/** The lines drawn over the picture while drawing (the lasso's outline, the ring around the brush). */
const GUIDE = { color: "#ffffff", shadow: "rgba(0, 0, 0, 0.7)", width: 1.5, dash: [6, 4] };

/** A new canvas of the given size. */
function makeCanvas(width, height, options = undefined) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return { canvas, context: canvas.getContext("2d", options) };
}

/** Give back the memory of a canvas: a canvas that is only forgotten may keep its pixels for a long time on iOS. */
function release(canvas) {
  canvas.width = 0;
  canvas.height = 0;
}

/** A rectangle {x0, y0, x1, y1} as the four numbers that getImageData wants: x, y, width, height. */
function area({ x0, y0, x1, y1 }) {
  return [x0, y0, x1 - x0, y1 - y0];
}

/** Whether an event is a Pencil *hovering* over the glass, not touching it: no button, no pressure. */
function isHover(event) {
  return event?.buttons === 0 && event?.pressure === 0;
}

export class DrawingLayer {
  #width;
  #height;
  #canvas;           // the drawing, as it is shown
  #ctx;
  #committed;        // the drawing as it was after the last finished change (see "Undo and redo" above)
  #committedCtx;
  #toImage;
  #onChange;
  #maxHistoryBytes;

  #tool = "brush";
  #baseSize = 12;
  #stroke = null;    // the stroke being drawn: {tool, last: {x, y, pressure}, rect, points}
  #touched = null;   // a rectangle that holds every pixel ever painted since the last clear
  #undo = [];        // finished changes, the last at the end: {rect, pixels}
  #redo = [];        // changes undone, the last undone at the end
  #historyBytes = 0; // the bytes of the pixels kept in #undo and #redo together

  /**
   * @param {number} width the display image's width, in its pixels
   * @param {number} height its height
   * @param {object} [options]
   * @param {(clientX: number, clientY: number) => {x: number, y: number}} [options.toImage] turns
   *   a point of the page into a point of the picture (`viewer.clientToImage`); without it, the
   *   in-between points of a stroke are not used
   * @param {() => void} [options.onChange] called when a change is finished: a stroke, a lasso or
   *   an erasing ends, or a change is undone or redone
   * @param {number} [options.maxHistoryBytes] how many bytes of pixels undo and redo may keep
   *   (default `HISTORY_BYTES`)
   */
  constructor(width, height, { toImage = null, onChange = null, maxHistoryBytes = HISTORY_BYTES } = {}) {
    this.#width = width;
    this.#height = height;
    this.#maxHistoryBytes = maxHistoryBytes;
    ({ canvas: this.#canvas, context: this.#ctx } = makeCanvas(width, height));
    // This one is only ever read from and written to by pixels, never shown: the browser keeps it
    // in ordinary memory, where reading it is quick.
    ({ canvas: this.#committed, context: this.#committedCtx } = makeCanvas(width, height, { willReadFrequently: true }));
    this.#toImage = toImage;
    this.#onChange = onChange;
  }

  // ------------------------------------------------------------------------- tools

  /**
   * Choose the tool. A stroke that is being drawn ends where it is.
   *
   * @param {"brush" | "lasso" | "eraser"} tool
   * @throws {RangeError} for any other name: a misspelling must not leave the old tool on unnoticed
   */
  setTool(tool) {
    if (!TOOLS.includes(tool)) throw new RangeError(`unknown tool "${tool}"; the tools are ${TOOLS.join(", ")}`);
    this.#endStroke();
    this.#tool = tool;
  }

  /**
   * Choose the size of the brush and the eraser.
   *
   * @param {number} px their width at the hardest touch, in picture pixels
   * @throws {RangeError} for a size that is not a positive number
   */
  setBaseSize(px) {
    if (!(px > 0 && Number.isFinite(px))) throw new RangeError(`a brush size is a positive number, not ${px}`);
    this.#baseSize = px;
  }

  // ------------------------------------------------------------------------- the Pencil

  /**
   * The Pencil touched the glass: a stroke begins. The brush and the eraser leave a dot at once
   * (a touch without a move is a dot); the lasso starts its outline.
   *
   * @param {PointerEvent} event the touch-down (for its pressure)
   * @param {{x: number, y: number}} point where, in picture pixels
   */
  pointerDown(event, point) {
    this.#endStroke();      // a stroke still open means its lift was lost: it ends where it was
    const start = { x: point.x, y: point.y, pressure: event?.pressure };
    this.#stroke = { tool: this.#tool, last: start, rect: null, points: [start] };
    if (this.#tool === "lasso") return;

    const ctx = this.#ctx;
    ctx.globalCompositeOperation = this.#tool === "eraser" ? "destination-out" : "source-over";
    ctx.fillStyle = COLOR_CSS;
    ctx.strokeStyle = COLOR_CSS;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const width = strokeWidth(this.#baseSize, start.pressure);
    ctx.beginPath();
    ctx.arc(start.x, start.y, width / 2, 0, 2 * Math.PI);
    ctx.fill();
    this.#grow(coveringRect([start], width / 2 + 1));
  }

  /**
   * The Pencil moved on the glass. The brush and the eraser draw to each new point; the lasso adds
   * them to its outline.
   *
   * @param {PointerEvent} event the move (for its pressure and its in-between points)
   * @param {{x: number, y: number}} point where the Pencil is now, in picture pixels
   * @returns {boolean} whether there is something new to show
   */
  pointerMove(event, point) {
    const stroke = this.#stroke;
    if (stroke === null || isHover(event)) return false;      // (a hover: a lift was lost; see isHover)

    for (const sample of this.#samples(event, point)) {
      if (stroke.tool === "lasso") {
        stroke.points.push(sample);
      } else {
        const width = strokeWidth(this.#baseSize, sample.pressure);
        const ctx = this.#ctx;
        ctx.lineWidth = width;
        ctx.beginPath();
        ctx.moveTo(stroke.last.x, stroke.last.y);
        ctx.lineTo(sample.x, sample.y);
        ctx.stroke();
        this.#grow(coveringRect([stroke.last, sample], width / 2 + 1));
      }
      stroke.last = sample;
    }
    return true;
  }

  /**
   * The Pencil left the glass: the stroke ends (the lasso fills). The lift adds no point of its
   * own, and its event is not read at all: when a lift was lost, the Viewer reports it late, with
   * the event of the *next* touch-down, whose pressure and points belong to another stroke.
   *
   * @param {PointerEvent} [event] not read (see above)
   * @param {{x: number, y: number}} [point] not used: the stroke ends at its last point
   */
  pointerUp(event, point) {
    this.#endStroke();
  }

  /**
   * The points a move brings: the in-between points the browser gathered, if it gives them and they
   * can be placed on the picture, or else the event's own point.
   */
  #samples(event, point) {
    const gathered = this.#toImage !== null && typeof event?.getCoalescedEvents === "function"
      ? event.getCoalescedEvents()
      : [];
    if (gathered.length === 0) return [{ x: point.x, y: point.y, pressure: event?.pressure }];
    return gathered.map((sample) => ({ ...this.#toImage(sample.clientX, sample.clientY), pressure: sample.pressure }));
  }

  /** Add a rectangle that was just painted on to the stroke's dirty rectangle (and to `#touched`). */
  #grow(rect) {
    const onPicture = clipRect(rect, this.#width, this.#height);
    if (onPicture === null) return;
    this.#stroke.rect = unionRect(this.#stroke.rect, onPicture);
    this.#touched = unionRect(this.#touched, onPicture);
  }

  /** End the stroke being drawn, if there is one, and keep it as a change that can be undone. */
  #endStroke() {
    const stroke = this.#stroke;
    if (stroke === null) return;
    this.#stroke = null;
    this.#ctx.globalCompositeOperation = "source-over";
    const rect = stroke.tool === "lasso" ? this.#fillLasso(stroke.points) : stroke.rect;
    if (rect !== null) this.#commit(rect);
  }

  /**
   * Fill the inside of the lasso's outline: every pixel whose centre is inside becomes the
   * drawing's colour, fully opaque. Points beyond the edge of the picture are first brought back
   * to the edge, so that a lasso drawn around a lesion at the border fills up to the border.
   *
   * @returns {{x0: number, y0: number, x1: number, y1: number} | null} the rectangle that changed
   */
  #fillLasso(points) {
    const width = this.#width;
    const height = this.#height;
    const outline = points.map(({ x, y }) => ({
      x: Math.min(Math.max(x, 0), width),
      y: Math.min(Math.max(y, 0), height),
    }));
    const rect = clipRect(coveringRect(outline), width, height);
    if (rect === null) return null;

    const [x, y, w, h] = area(rect);
    const inside = rasterizePolygon(outline, x, y, w, h);
    if (!inside.includes(1)) return null;

    const image = this.#ctx.getImageData(x, y, w, h);
    const [red, green, blue] = DRAWING_COLOR;
    for (let i = 0; i < inside.length; i++) {
      if (inside[i] === 0) continue;
      image.data[i * 4] = red;
      image.data[i * 4 + 1] = green;
      image.data[i * 4 + 2] = blue;
      image.data[i * 4 + 3] = 255;
    }
    this.#ctx.putImageData(image, x, y);
    this.#touched = unionRect(this.#touched, rect);
    return rect;
  }

  // ------------------------------------------------------------------------- undo and redo

  /**
   * Keep a finished change that touched `rect`: its "before" comes from `#committed`, which is
   * then brought up to date with the drawing.
   */
  #commit(rect) {
    const [x, y, w, h] = area(rect);
    const pixels = this.#committedCtx.getImageData(x, y, w, h);
    for (const undone of this.#redo) this.#historyBytes -= undone.pixels.data.byteLength;
    this.#redo = [];                                                  // a new change forgets what was undone
    this.#undo.push({ rect, pixels });
    this.#historyBytes += pixels.data.byteLength;
    this.#trimHistory();
    this.#committedCtx.putImageData(this.#ctx.getImageData(x, y, w, h), x, y);
    this.#onChange?.();
  }

  /**
   * Forget the oldest changes while there are more than `HISTORY_LIMIT` of them, or while their
   * pixels take more than the byte budget. (A single change larger than the whole budget is then
   * not kept at all: the iPad's memory comes first.)
   */
  #trimHistory() {
    while (this.#undo.length > HISTORY_LIMIT || (this.#undo.length > 0 && this.#historyBytes > this.#maxHistoryBytes)) {
      this.#historyBytes -= this.#undo.shift().pixels.data.byteLength;
    }
  }

  /** Swap the pixels a change keeps with those on the canvas: that undoes it, or redoes it. */
  #swap(change) {
    const [x, y, w, h] = area(change.rect);
    const now = this.#ctx.getImageData(x, y, w, h);
    this.#ctx.putImageData(change.pixels, x, y);
    this.#committedCtx.putImageData(change.pixels, x, y);
    change.pixels = now;
  }

  /** Whether there is a change to undo. */
  get canUndo() {
    return this.#undo.length > 0 || this.#stroke !== null;
  }

  /** Whether there is a change to redo. */
  get canRedo() {
    return this.#redo.length > 0;
  }

  /**
   * Undo the last change. A stroke that is being drawn ends first, so it is the one undone.
   *
   * @returns {boolean} false when there was nothing to undo
   */
  undo() {
    this.#endStroke();
    const change = this.#undo.pop();
    if (change === undefined) return false;
    this.#swap(change);
    this.#redo.push(change);
    this.#onChange?.();
    return true;
  }

  /**
   * Redo the last change that was undone.
   *
   * @returns {boolean} false when there was nothing to redo
   */
  redo() {
    this.#endStroke();
    const change = this.#redo.pop();
    if (change === undefined) return false;
    this.#swap(change);
    this.#undo.push(change);
    this.#onChange?.();
    return true;
  }

  // ------------------------------------------------------------------------- the drawing as a whole

  /**
   * Whether nothing is drawn: no pixel with an alpha of 128 or more (the line the server draws
   * too, so that "Finish" never sends what the server would call empty).
   *
   * @returns {boolean}
   */
  isEmpty() {
    const touched = this.#touched;
    if (touched === null) return true;
    const [x, y, w, h] = area(touched);
    return maskBBox(this.#ctx.getImageData(x, y, w, h).data, w, h) === null;
  }

  /** Forget the drawing and its history: an empty layer, as new. */
  clear() {
    this.#stroke = null;
    this.#ctx.globalCompositeOperation = "source-over";
    this.#ctx.clearRect(0, 0, this.#width, this.#height);
    this.#committedCtx.clearRect(0, 0, this.#width, this.#height);
    this.#touched = null;
    this.#undo = [];
    this.#redo = [];
    this.#historyBytes = 0;
  }

  /**
   * The drawing as the server wants it: a PNG of the smallest box that holds every drawn pixel,
   * white where drawn and transparent elsewhere, and where that box is on the picture.
   *
   * Everything is read from the layer before the first `await`, so the layer may be destroyed
   * while the PNG is being made (the screen saves a last draft as it closes).
   *
   * @returns {Promise<{blob: Blob, offsetX: number, offsetY: number} | null>} offsets in display
   *   pixels; null when nothing is drawn
   */
  async exportCrop() {
    const touched = this.#touched;
    if (touched === null) return null;
    const [tx, ty, tw, th] = area(touched);
    const box = maskBBox(this.#ctx.getImageData(tx, ty, tw, th).data, tw, th);
    if (box === null) return null;

    const offsetX = tx + box.x0;
    const offsetY = ty + box.y0;
    const width = box.x1 - box.x0;
    const height = box.y1 - box.y0;
    const crop = this.#ctx.getImageData(offsetX, offsetY, width, height);
    binarize(crop.data, WHITE);

    const { canvas, context } = makeCanvas(width, height);
    context.putImageData(crop, 0, 0);
    try {
      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob((made) => (made ? resolve(made) : reject(new Error("the drawing could not be made into a PNG"))), "image/png");
      });
      return { blob, offsetX, offsetY };
    } finally {
      release(canvas);
    }
  }

  /**
   * Put a saved mask on the layer, in place of what is drawn: the drawing to go on with (an
   * annotation drawn again, or a draft that was not finished). Its pixels count as drawn by the
   * rule of raster.js `binarize`, which reads the server's masks (white on black) and the page's own
   * (white or the drawing's colour, on transparent) alike. The history starts again: the mask is
   * where the drawing starts, not a change that undo would take away.
   *
   * @param {CanvasImageSource & {width: number, height: number}} bitmap the mask, at display size
   *   (an ImageBitmap, an image or a canvas)
   * @param {number} offsetX where its top-left corner goes, in display pixels
   * @param {number} offsetY
   */
  loadMask(bitmap, offsetX, offsetY) {
    this.clear();
    const x = Math.round(offsetX);
    const y = Math.round(offsetY);
    const rect = clipRect({ x0: x, y0: y, x1: x + bitmap.width, y1: y + bitmap.height }, this.#width, this.#height);
    if (rect === null) return;

    const { canvas, context } = makeCanvas(bitmap.width, bitmap.height, { willReadFrequently: true });
    context.drawImage(bitmap, 0, 0);
    const image = context.getImageData(0, 0, bitmap.width, bitmap.height);
    release(canvas);
    binarize(image.data, DRAWING_COLOR);
    this.#ctx.putImageData(image, x, y);
    this.#committedCtx.putImageData(image, x, y);
    this.#touched = rect;
  }

  // ------------------------------------------------------------------------- showing it

  /**
   * Draw the layer over the picture: the Viewer's overlay (`viewer.setOverlayRenderer`), which
   * calls this on every frame with `ctx` set up so that one unit is one picture pixel. Draws the
   * drawing, see-through; while the lasso is being drawn, its outline (with a dashed line back to
   * where it began, which is how it will be closed); while the brush or the eraser is on the glass,
   * a ring as wide as the line it draws.
   *
   * @param {CanvasRenderingContext2D} ctx
   * @param {{scale: number}} view the Viewer's view: lines are kept a fixed size on the screen
   */
  render(ctx, view) {
    if (this.#touched !== null) {
      ctx.globalAlpha = DRAWING_OPACITY;
      ctx.drawImage(this.#canvas, 0, 0);
      ctx.globalAlpha = 1;
    }
    const stroke = this.#stroke;
    if (stroke === null) return;

    const pixel = 1 / view.scale;      // one screen pixel, in picture pixels
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (stroke.tool === "lasso") {
      const points = stroke.points;
      const first = points[0];
      const last = stroke.last;
      traceGuide(ctx, pixel, () => {
        ctx.moveTo(first.x, first.y);
        for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
      });
      ctx.setLineDash(GUIDE.dash.map((length) => length * pixel));
      traceGuide(ctx, pixel, () => {
        ctx.moveTo(last.x, last.y);
        ctx.lineTo(first.x, first.y);
      });
      ctx.setLineDash([]);
    } else {
      const radius = strokeWidth(this.#baseSize, stroke.last.pressure) / 2;
      traceGuide(ctx, pixel, () => ctx.arc(stroke.last.x, stroke.last.y, radius, 0, 2 * Math.PI));
    }
  }

  /**
   * Give back the memory of the canvases. Call it when the screen is left; the layer cannot be
   * used afterwards.
   */
  destroy() {
    this.#stroke = null;
    this.#touched = null;
    this.#undo = [];
    this.#redo = [];
    this.#historyBytes = 0;
    release(this.#canvas);
    release(this.#committed);
  }
}

/**
 * Stroke a guide line (traced by `trace`) twice: a dark one under a light one, a fixed number of
 * screen pixels wide at every zoom, so that it shows on dark and light parts of the picture alike.
 */
function traceGuide(ctx, pixel, trace) {
  for (const [color, width] of [[GUIDE.shadow, GUIDE.width + 2], [GUIDE.color, GUIDE.width]]) {
    ctx.beginPath();
    trace();
    ctx.strokeStyle = color;
    ctx.lineWidth = width * pixel;
    ctx.stroke();
  }
}
