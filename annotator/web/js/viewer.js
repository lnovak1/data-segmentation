/**
 * viewer.js: the canvas that shows the picture, and what hands do to it.
 *
 * A `Viewer` owns one <canvas>. It draws the picture (the *display image* that the server made
 * for the iPad, see annotator/annotator/infrastructure/display_images.py) with a **view**
 * (geometry.js: where the picture is and how large), the boxes of the project on top of it, and
 * whatever a later step asks it to draw
 * (the strokes being made, the saved annotations). It reads the hands:
 *
 *  - **Fingers move the picture.** One finger pans. Two fingers pinch to zoom and pan at once. A
 *    quick tap of two fingers is an "undo" (the gesture of drawing apps).
 *  - **Only the Pencil paints.** The Viewer does not draw anything itself: it reports what the
 *    Pencil does (`pen-down`, `pen-move`, `pen-up`, `pen-tap`) and the drawing layer of the next
 *    step turns that into strokes, but only when the person is in drawing mode.
 *  - **With `?desktop=1` in the address** (for trying the page on a computer, never on the iPad):
 *    the left button of the mouse acts as the Pencil, the wheel zooms, a drag with the right
 *    button pans.
 *
 * ## Coordinates
 *
 * Everything the Viewer says or is told is in the pixels of the **display image**, with the
 * origin at the picture's top-left corner. (The server's boxes and masks are in the pixels of the
 * original file; the original times `display_scale` is the display image. For the images that are
 * not shrunk, `display_scale` is 1.0 and the two are the same.) The one exception is `setBoxes`,
 * which is given the server's boxes as they are and converts them itself.
 *
 * ## Events (`viewer.on(name, callback)`)
 *
 * | name           | payload                    | when                                                        |
 * |----------------|----------------------------|-------------------------------------------------------------|
 * | `view-changed` | `{scale, tx, ty}`          | the picture moved or zoomed                                 |
 * | `undo`         | none                       | two fingers tapped (both down and up in 300 ms, each moving less than 10 pixels) |
 * | `pen-down`     | `{x, y, event}`            | the Pencil touched the glass                                |
 * | `pen-move`     | `{x, y, event}`            | the Pencil moved while touching (not while hovering)        |
 * | `pen-up`       | `{x, y, event}`            | the Pencil left the glass (also when the system cancels the touch, or when a new touch finds one still open: a lift that was lost) |
 * | `pen-tap`      | `{x, y, event}`            | after `pen-up`, if the touch was a tap: 300 ms or less, moving less than 10 pixels |
 *
 * `x` and `y` are picture coordinates. `event` is the browser's own PointerEvent, for what the
 * Viewer does not interpret: its `pressure`, and `getCoalescedEvents()` (all the points a fast
 * stroke passed through between two events; convert them with `clientToImage`).
 *
 * ## What a later step may draw
 *
 * `setOverlayRenderer(fn)` gives a function `fn(ctx, view)` that is called on every frame, after
 * the picture and before the boxes. `ctx` is already set up so that one unit is one picture
 * pixel: `ctx.drawImage(strokesCanvas, 0, 0)` puts a canvas of the picture's size exactly on the
 * picture. Draw only; do not change the canvas size. When what it draws changes, call
 * `viewer.requestRender()`.
 *
 * ## Drawing, in short
 *
 * The picture is redrawn on `requestAnimationFrame` (at most once per screen refresh) when
 * something asked for it. The canvas has the drawing area's size times `devicePixelRatio`, so on a
 * Retina iPad one canvas pixel is one screen pixel and nothing is blurred. At a zoom of 2 or more
 * the picture is drawn without smoothing, so that the dentist sees the real pixels, as squares.
 *
 * ## Adjustments
 *
 * Brightness, contrast, gamma and invert (lut.js) are applied by one pass over the picture's
 * pixels, 100 ms after the last change of a slider, and the adjusted copy is kept on a canvas of
 * its own to be drawn from. With nothing to adjust, no pass is made and no copy is kept.
 *
 * Like the other plain modules of the page, this one touches the browser (`window`, `document`)
 * only inside its methods, never when it is loaded, so that Node can load it for the tests.
 */

import {
  MAX_SCALE,
  boxToRect,
  clampView,
  fitImage,
  fitRect,
  imageToScreen,
  pinchView,
  screenToImage,
  zoomAt,
} from "./geometry.js";
import { applyLut, buildLut, isIdentity, normalizeAdjustments } from "./lut.js";

/** The events of a Viewer. */
const EVENTS = ["view-changed", "undo", "pen-down", "pen-move", "pen-up", "pen-tap"];

/** A tap lasts at most this long (milliseconds)... */
const TAP_MAX_MS = 300;
/** ...and moves less than this (screen pixels). */
const TAP_MAX_MOVE = 10;

/** The adjustments are applied this long (milliseconds) after the last slider event. */
const ADJUST_DELAY_MS = 100;

/** From this scale up the picture is drawn without smoothing: each of its pixels is a visible square. */
const PIXEL_ZOOM = 2;

/** How fast the wheel zooms: a notch of 100 makes the picture about 22% larger. */
const WHEEL_SPEED = 0.002;
/** A pinch on a trackpad arrives as a wheel with the Ctrl key, in much smaller steps. */
const TRACKPAD_PINCH_SPEED = 0.01;

/** The colour of a box that still has to be dealt with, and of one that is resolved. */
export const BOX_COLORS = Object.freeze({ todo: "#ffd60a", done: "#30d158" });
/** A dark edge under the box lines, so that they show on light parts of the picture too. */
const BOX_SHADOW = "rgba(0, 0, 0, 0.6)";
/** The lines of the boxes: width and dashes, in screen pixels, the same at every zoom. */
const BOX_LINE_WIDTH = 2;
const BOX_DASH = [8, 6];

/**
 * Whether the address asks for the desktop mode: `?desktop=1`. The mouse then acts as the Pencil,
 * which is how the page is tried on a computer. The iPad never uses it.
 *
 * @param {string} [search] the part of the address from "?" on (default: this page's)
 * @returns {boolean}
 */
export function isDesktopMode(search = globalThis.location?.search ?? "") {
  return new URLSearchParams(search).get("desktop") === "1";
}

/** The distance between two points. */
function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** A new canvas of the given size. */
function makeCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/** Give back the memory of a canvas: a canvas that is only forgotten may keep its pixels for a long time on iOS. */
function release(canvas) {
  canvas.width = 0;
  canvas.height = 0;
}

/**
 * The pixels of a picture, as red, green, blue and alpha numbers in a row (`ImageData.data`).
 * The picture is drawn on a canvas just long enough to read it back.
 */
function readPixels(picture) {
  const scratch = makeCanvas(picture.width, picture.height);
  const context = scratch.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0);
  const { data } = context.getImageData(0, 0, picture.width, picture.height);
  release(scratch);
  return data;
}

export class Viewer {
  // --- the canvas
  #canvas;
  #ctx;
  #cssWidth = 0;          // the size of the drawing area in CSS pixels (what a finger measures in)...
  #cssHeight = 0;
  #pixelRatio = 1;        // ...and how many device pixels a CSS pixel is (2 on a Retina iPad)
  #resizeObserver = null;
  #frame = null;          // the animation frame that is waiting to draw, if any
  #destroyed = false;

  // --- the picture and where it is
  #bitmap = null;
  #displayScale = 1;
  #view = { scale: 1, tx: 0, ty: 0 };
  #fitted = true;         // the whole picture is shown, and a change of the area's shape shows it whole again

  // --- what is drawn over it
  #boxes = [];
  #boxesVisible = true;
  #overlay = null;

  // --- adjustments
  #adjustments = normalizeAdjustments(null);
  #adjustTimer = null;
  #original = null;       // the pixels of the picture, read once, when they are first needed
  #adjusted = null;       // the canvas that holds the adjusted copy, or null when nothing is adjusted
  #adjustedData = null;   // the ImageData that is filled on each pass and put on that canvas

  // --- the hands
  #desktop;
  #listeners = new Map(EVENTS.map((name) => [name, new Set()]));
  #pen = null;            // the Pencil (or, in desktop mode, the left button) while it touches the glass
  #touches = new Map();   // the fingers on the glass: pointerId -> {start, now}
  #session = null;        // from the first finger down to the last up: {start, fingers, moved}
  #gesture = null;        // how the pan or pinch began: {view, a, b}; b is missing for one finger
  #mousePan = null;       // a right-button drag (desktop mode)

  /**
   * @param {HTMLCanvasElement} canvas it should fill its container (CSS `width: 100%; height: 100%`),
   *   whose `touch-action` must be `none` so that the browser hands every touch to this class
   * @param {object} [options]
   * @param {boolean} [options.desktop] whether the mouse acts as the Pencil (default: `?desktop=1`)
   */
  constructor(canvas, { desktop = isDesktopMode() } = {}) {
    this.#canvas = canvas;
    this.#ctx = canvas.getContext("2d");
    this.#desktop = desktop;

    canvas.addEventListener("pointerdown", this.#onPointerDown);
    canvas.addEventListener("pointermove", this.#onPointerMove);
    canvas.addEventListener("pointerup", this.#onPointerUp);
    canvas.addEventListener("pointercancel", this.#onPointerCancel);
    canvas.addEventListener("wheel", this.#onWheel, { passive: false });      // not passive: it calls preventDefault
    canvas.addEventListener("contextmenu", this.#onContextMenu);

    if (typeof globalThis.ResizeObserver === "function") {
      this.#resizeObserver = new globalThis.ResizeObserver(() => this.resize());
      this.#resizeObserver.observe(canvas);
    }
    this.resize();
  }

  // ------------------------------------------------------------------------- what the page tells it

  /**
   * Show a picture. The view starts with the whole picture, in the middle of the drawing area.
   *
   * @param {CanvasImageSource & {width: number, height: number}} bitmap what to draw: an ImageBitmap,
   *   an image or a canvas, with its `width` and `height`
   * @param {number} [displayScale] the image's `display_scale`: how much smaller the display image
   *   is than the original file, whose pixels the boxes are in (1.0 if it is not shrunk)
   */
  setImage(bitmap, displayScale = 1) {
    this.#dropAdjusted();
    this.#original = null;
    this.#cancelAdjustment();
    this.#bitmap = bitmap;
    this.#displayScale = displayScale;
    this.#applyAdjustments();      // at once, not after the delay: the person has waited for the picture already
    this.#fit();
    this.requestRender();
  }

  /**
   * Change how the picture is shown. The pass over the picture's pixels runs 100 ms after the last
   * call, so a slider that is being dragged (a call for every movement) costs one pass at the end,
   * and the slider itself stays smooth. May be called before `setImage`: the adjustments are then
   * applied as the picture arrives.
   *
   * @param {{brightness?: number, contrast?: number, gamma?: number, invert?: boolean}} adjustments
   *   see lut.js; what is missing is neutral
   */
  setAdjustments(adjustments) {
    this.#adjustments = normalizeAdjustments(adjustments);
    if (this.#bitmap === null) return;
    this.#cancelAdjustment();
    this.#adjustTimer = setTimeout(() => {
      this.#adjustTimer = null;
      this.#applyAdjustments();
    }, ADJUST_DELAY_MS);
  }

  /**
   * The boxes to draw: the list the server gives for the image, as it is (`{box_id, xmin, ymin,
   * xmax, ymax, resolved, ...}` in the pixels of the original file). A resolved box is drawn in
   * green, any other in yellow. Call it again when the list changes.
   *
   * @param {{xmin: number, ymin: number, xmax: number, ymax: number, resolved?: boolean}[]} boxes
   */
  setBoxes(boxes) {
    this.#boxes = [...boxes];
    this.requestRender();
  }

  /** Show or hide the boxes. */
  setBoxesVisible(visible) {
    this.#boxesVisible = visible;
    this.requestRender();
  }

  /**
   * Draw something over the picture on every frame (see the top of this file).
   *
   * @param {((ctx: CanvasRenderingContext2D, view: {scale: number, tx: number, ty: number}) => void) | null} fn
   *   or null to stop
   */
  setOverlayRenderer(fn) {
    this.#overlay = fn;
    this.requestRender();
  }

  /**
   * Zoom so that a rectangle of the picture is in the middle of the drawing area, with room around it.
   * The zoom is as large as the area allows, but never beyond the limits (the whole picture;
   * 16 screen pixels to a picture pixel). A rectangle with no area is ignored.
   *
   * @param {{x0: number, y0: number, x1: number, y1: number}} rect in picture pixels
   * @param {number} [marginFactor] the room around it, as a share of its own size, on each side
   */
  zoomToRect(rect, marginFactor = 1.0) {
    if (!(rect.x1 > rect.x0 && rect.y1 > rect.y0)) return;
    if (this.#setView(fitRect(rect, this.#cssWidth, this.#cssHeight, marginFactor))) this.#fitted = false;
  }

  /**
   * Listen to an event.
   *
   * @param {"view-changed" | "undo" | "pen-down" | "pen-move" | "pen-up" | "pen-tap"} event
   * @param {(payload?: any) => void} callback
   * @returns {() => void} call it to stop listening
   * @throws {Error} for a name that is not an event: a misspelling would otherwise listen for ever to nothing
   */
  on(event, callback) {
    const callbacks = this.#listeners.get(event);
    if (callbacks === undefined) {
      throw new Error(`Viewer has no event "${event}"; its events are ${EVENTS.join(", ")}`);
    }
    callbacks.add(callback);
    return () => callbacks.delete(callback);
  }

  /** Draw again on the next frame. For whoever draws through `setOverlayRenderer`, when that changed. */
  requestRender() {
    if (this.#frame !== null || this.#destroyed) return;
    this.#frame = globalThis.requestAnimationFrame(() => {
      this.#frame = null;
      this.#draw();
    });
  }

  /** A copy of the current view: `{scale, tx, ty}` (see geometry.js). */
  get view() {
    return { ...this.#view };
  }

  /**
   * The point of the picture that is under a point of the page: for the coalesced events of a
   * Pencil stroke, and for anything else that has a `clientX` and `clientY`.
   *
   * @param {number} clientX
   * @param {number} clientY
   * @returns {{x: number, y: number}} in picture pixels
   */
  clientToImage(clientX, clientY) {
    const box = this.#canvas.getBoundingClientRect();
    return screenToImage(this.#view, clientX - box.left, clientY - box.top);
  }

  /**
   * Measure the drawing area again. Called by itself when the area changes (the iPad is turned);
   * the page may call it after laying the canvas out. If the whole picture was in view, the whole
   * picture is shown again in the new shape; if it was zoomed, the point that was in the middle
   * stays in the middle.
   */
  resize() {
    const width = this.#canvas.clientWidth;
    const height = this.#canvas.clientHeight;
    const pixelRatio = globalThis.devicePixelRatio || 1;
    if (width === this.#cssWidth && height === this.#cssHeight && pixelRatio === this.#pixelRatio) return;

    const before = { width: this.#cssWidth, height: this.#cssHeight };
    this.#cssWidth = width;
    this.#cssHeight = height;
    this.#pixelRatio = pixelRatio;
    // (setting the size clears the canvas, so it is only done when the size really changed)
    this.#canvas.width = Math.max(1, Math.round(width * pixelRatio));
    this.#canvas.height = Math.max(1, Math.round(height * pixelRatio));

    if (this.#bitmap !== null) {
      if (this.#fitted || before.width === 0 || before.height === 0) {
        this.#fit();
      } else {
        const { scale, tx, ty } = this.#view;
        this.#setView({ scale, tx: tx + (width - before.width) / 2, ty: ty + (height - before.height) / 2 });
      }
    }
    this.requestRender();
  }

  /**
   * Stop: remove the listeners, cancel what is waiting, and give back the memory of the canvases.
   * Call it when the screen is left; the Viewer cannot be used afterwards. Calling it twice is harmless.
   */
  destroy() {
    if (this.#destroyed) return;
    this.#destroyed = true;
    const canvas = this.#canvas;
    canvas.removeEventListener("pointerdown", this.#onPointerDown);
    canvas.removeEventListener("pointermove", this.#onPointerMove);
    canvas.removeEventListener("pointerup", this.#onPointerUp);
    canvas.removeEventListener("pointercancel", this.#onPointerCancel);
    canvas.removeEventListener("wheel", this.#onWheel);
    canvas.removeEventListener("contextmenu", this.#onContextMenu);
    this.#resizeObserver?.disconnect();

    this.#cancelAdjustment();
    if (this.#frame !== null) globalThis.cancelAnimationFrame(this.#frame);
    this.#frame = null;
    this.#dropAdjusted();
    this.#original = null;
    this.#bitmap = null;
    this.#overlay = null;
    this.#touches.clear();
    this.#pen = this.#session = this.#gesture = this.#mousePan = null;
    for (const callbacks of this.#listeners.values()) callbacks.clear();
    release(canvas);
  }

  // ------------------------------------------------------------------------- the view

  /** The smallest scale: the whole picture in the drawing area. */
  #minScale() {
    return fitImage(this.#bitmap.width, this.#bitmap.height, this.#cssWidth, this.#cssHeight).scale;
  }

  /** The largest scale (a drawing area so large that the whole picture is above it would not be usable). */
  #maxScale() {
    return Math.max(MAX_SCALE, this.#minScale());
  }

  /** Show the whole picture, in the middle. */
  #fit() {
    this.#fitted = true;
    if (this.#bitmap !== null && this.#hasSize()) {
      this.#setView(fitImage(this.#bitmap.width, this.#bitmap.height, this.#cssWidth, this.#cssHeight));
    }
  }

  #hasSize() {
    return this.#cssWidth > 0 && this.#cssHeight > 0;
  }

  /**
   * Put the view in place, the one door every change of the view goes through. A scale beyond the
   * limits is held at them (about the middle of the drawing area), a picture that would be pushed out of
   * sight is held in sight, and a view that is not made of numbers (a division by zero somewhere)
   * is refused, because a view of NaNs would blank the screen for good.
   *
   * @returns {boolean} whether the view changed
   */
  #setView(wanted) {
    if (this.#bitmap === null || !this.#hasSize()) return false;
    const limited = zoomAt(wanted, 1, this.#cssWidth / 2, this.#cssHeight / 2, this.#minScale(), this.#maxScale());
    const next = clampView(limited, this.#bitmap.width, this.#bitmap.height, this.#cssWidth, this.#cssHeight);
    if (![next.scale, next.tx, next.ty].every(Number.isFinite)) return false;
    const now = this.#view;
    if (next.scale === now.scale && next.tx === now.tx && next.ty === now.ty) return false;

    this.#view = next;
    this.#emit("view-changed", { ...next });
    this.requestRender();
    return true;
  }

  /** The point of the drawing area (CSS pixels from its top-left corner) at which a pointer event happened. */
  #local(event) {
    const box = this.#canvas.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  }

  /** That point as a point of the picture. */
  #toImage(point) {
    return screenToImage(this.#view, point.x, point.y);
  }

  // ------------------------------------------------------------------------- the events

  #emit(name, payload) {
    for (const callback of [...this.#listeners.get(name)]) {
      try {
        callback(payload);
      } catch (error) {
        // a mistake in a listener (a later step's drawing code) must not stop the fingers working
        console.error(`Viewer: a listener of "${name}" failed`, error);
      }
    }
  }

  // ------------------------------------------------------------------------- the hands

  /**
   * Who is touching: "pen", "touch", "mouse-pan" (desktop mode: the right button), or null for a
   * pointer that is none of our business (a mouse, when it is not desktop mode).
   */
  #roleOf(event) {
    switch (event.pointerType) {
      case "pen":
        return "pen";
      case "touch":
        return "touch";
      case "mouse":
        if (!this.#desktop) return null;
        if (event.button === 0) return "pen";
        if (event.button === 2) return "mouse-pan";
        return null;
      default:
        return null;
    }
  }

  #onPointerDown = (event) => {
    const role = this.#roleOf(event);
    if (role === null || this.#bitmap === null) return;
    event.preventDefault();      // no text selection, no compatibility mouse events
    try {
      // keep receiving this pointer's events when it leaves the canvas (a stroke that goes over the toolbar)
      this.#canvas.setPointerCapture(event.pointerId);
    } catch {
      // a pointer that is already gone, or one that was not made by a real device
    }
    const point = this.#local(event);
    if (role === "pen") this.#penDown(event, point);
    else if (role === "touch") this.#touchDown(event, point);
    else this.#mousePanDown(event, point);
  };

  #onPointerMove = (event) => {
    const id = event.pointerId;
    if (this.#pen?.id === id) this.#penMove(event);
    else if (this.#touches.has(id)) this.#touchMove(event);
    else if (this.#mousePan?.id === id) this.#mousePanMove(event);
  };

  #onPointerUp = (event) => this.#pointerEnd(event, false);

  #onPointerCancel = (event) => this.#pointerEnd(event, true);

  #pointerEnd(event, cancelled) {
    const id = event.pointerId;
    if (this.#pen?.id === id) this.#penUp(event, cancelled);
    else if (this.#touches.has(id)) this.#touchUp(event, cancelled);
    else if (this.#mousePan?.id === id) this.#mousePan = null;
  }

  #onContextMenu = (event) => event.preventDefault();      // the right button pans; no menu

  #onWheel = (event) => {
    if (!this.#desktop || this.#bitmap === null) return;
    event.preventDefault();      // the page must not scroll, and Ctrl + wheel must not zoom the page
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 100 : 1;      // lines, pages, pixels
    const speed = event.ctrlKey ? TRACKPAD_PINCH_SPEED : WHEEL_SPEED;
    const factor = Math.exp(-event.deltaY * unit * speed);      // a turn away from the person zooms in
    const point = this.#local(event);
    if (this.#setView(zoomAt(this.#view, factor, point.x, point.y, this.#minScale(), this.#maxScale()))) {
      this.#fitted = false;
    }
  };

  // --- the Pencil

  #penDown(event, point) {
    // There is one Pencil, so a touch of it while a stroke is still open means that the lift was
    // never reported (Safari can lose an event). The old stroke ends where the Pencil last was;
    // left open, the next stroke would be joined to it by a straight line.
    if (this.#pen !== null) this.#penUp(event, true);
    // The hand that holds the Pencil must not move the picture: whatever it touched is forgotten.
    this.#touches.clear();
    this.#session = this.#gesture = null;
    this.#pen = { id: event.pointerId, start: point, last: point, time: event.timeStamp, moved: false };
    this.#emit("pen-down", { ...this.#toImage(point), event });
  }

  #penMove(event) {
    const pen = this.#pen;
    const point = this.#local(event);
    pen.last = point;
    if (distance(point, pen.start) >= TAP_MAX_MOVE) pen.moved = true;
    this.#emit("pen-move", { ...this.#toImage(point), event });
  }

  #penUp(event, cancelled) {
    const pen = this.#pen;
    this.#pen = null;
    // A cancel brings no position (its coordinates are 0, 0), so it ends where the Pencil last was.
    const point = cancelled ? pen.last : this.#local(event);
    const at = this.#toImage(point);
    this.#emit("pen-up", { ...at, event });
    const isTap = !cancelled && !pen.moved && distance(point, pen.start) < TAP_MAX_MOVE
      && event.timeStamp - pen.time <= TAP_MAX_MS;
    if (isTap) this.#emit("pen-tap", { ...at, event });
  }

  // --- the fingers

  #touchDown(event, point) {
    if (this.#pen !== null) return;      // a palm resting next to the Pencil
    // A primary touch is the first finger on a glass with no other finger on it. So a finger still
    // in the list is one whose lift was never reported (Safari can lose a pointerup or a
    // pointercancel), and it is forgotten: left there, it would be half of a phantom pinch for ever.
    if (event.isPrimary) this.#touches.clear();
    if (this.#touches.size === 0) this.#session = { start: event.timeStamp, fingers: 0, moved: false };
    this.#touches.set(event.pointerId, { start: point, now: point });
    this.#session.fingers = Math.max(this.#session.fingers, this.#touches.size);
    this.#anchorGesture();
  }

  /**
   * Begin measuring the gesture from where it stands: the view now, and where the first two
   * fingers are now. Done whenever a finger arrives or leaves, so that the picture never jumps
   * (a pinch of which one finger is lifted goes on as a pan under the other).
   */
  #anchorGesture() {
    const [a, b] = [...this.#touches.values()].map((touch) => touch.now);
    this.#gesture = { view: this.#view, a, b };
  }

  #touchMove(event) {
    const touch = this.#touches.get(event.pointerId);
    touch.now = this.#local(event);
    const session = this.#session;
    if (distance(touch.now, touch.start) >= TAP_MAX_MOVE) session.moved = true;
    // Fingers that have hardly moved, and only just touched down, may be a tap: the picture waits.
    if (!session.moved && event.timeStamp - session.start <= TAP_MAX_MS) return;

    const { view, a, b } = this.#gesture;
    const [first, second] = [...this.#touches.values()].map((finger) => finger.now);
    const wanted = b === undefined
      ? { scale: view.scale, tx: view.tx + first.x - a.x, ty: view.ty + first.y - a.y }      // one finger: pan
      : pinchView(view, a, b, first, second, this.#minScale(), this.#maxScale());            // two: pinch
    if (this.#setView(wanted)) this.#fitted = false;
  }

  #touchUp(event, cancelled) {
    this.#touches.delete(event.pointerId);
    if (this.#touches.size > 0) {
      this.#anchorGesture();
      return;
    }
    const session = this.#session;
    this.#session = this.#gesture = null;
    const isTap = !cancelled && session.fingers === 2 && !session.moved
      && event.timeStamp - session.start <= TAP_MAX_MS;
    if (isTap) this.#emit("undo");
  }

  // --- the mouse (desktop mode)

  #mousePanDown(event, point) {
    this.#mousePan = { id: event.pointerId, start: point, view: this.#view };
  }

  #mousePanMove(event) {
    const { start, view } = this.#mousePan;
    const point = this.#local(event);
    if (this.#setView({ scale: view.scale, tx: view.tx + point.x - start.x, ty: view.ty + point.y - start.y })) {
      this.#fitted = false;
    }
  }

  // ------------------------------------------------------------------------- adjustments

  #cancelAdjustment() {
    clearTimeout(this.#adjustTimer);
    this.#adjustTimer = null;
  }

  /**
   * Make the adjusted copy of the picture, from its original pixels (never from the result of a
   * pass before: that would pile the adjustments up). With nothing to adjust, the copy is dropped
   * and the picture is drawn as it came.
   */
  #applyAdjustments() {
    if (this.#bitmap === null) return;
    if (isIdentity(this.#adjustments)) {
      this.#dropAdjusted();
      this.requestRender();
      return;
    }
    const { width, height } = this.#bitmap;
    this.#original ??= readPixels(this.#bitmap);
    this.#adjustedData ??= new ImageData(width, height);
    applyLut(this.#original, this.#adjustedData.data, buildLut(this.#adjustments));
    this.#adjusted ??= makeCanvas(width, height);
    this.#adjusted.getContext("2d").putImageData(this.#adjustedData, 0, 0);
    this.requestRender();
  }

  /** Forget the adjusted copy and give back its memory. */
  #dropAdjusted() {
    if (this.#adjusted !== null) release(this.#adjusted);
    this.#adjusted = null;
    this.#adjustedData = null;
  }

  // ------------------------------------------------------------------------- drawing

  #draw() {
    const ctx = this.#ctx;
    const ratio = this.#pixelRatio;
    const view = this.#view;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.#canvas.width, this.#canvas.height);
    if (this.#bitmap === null) return;

    // 1. The picture. The transform maps picture pixels to device pixels: first the view (screen
    //    = picture * scale + t, in CSS pixels), then the device pixel ratio.
    ctx.setTransform(ratio * view.scale, 0, 0, ratio * view.scale, ratio * view.tx, ratio * view.ty);
    const smooth = view.scale < PIXEL_ZOOM;
    ctx.imageSmoothingEnabled = smooth;
    if (smooth) ctx.imageSmoothingQuality = "high";
    ctx.drawImage(this.#adjusted ?? this.#bitmap, 0, 0);

    // 2. What a later step draws over it (the strokes, the saved annotations), in picture pixels.
    if (this.#overlay !== null) {
      ctx.save();
      try {
        this.#overlay(ctx, { ...view });
      } catch (error) {
        console.error("Viewer: the overlay renderer failed", error);
      } finally {
        ctx.restore();
      }
    }

    // 3. The boxes.
    if (this.#boxesVisible && this.#boxes.length > 0) this.#drawBoxes(ctx);
  }

  /**
   * The boxes are drawn in screen pixels, not in picture pixels: a line in picture pixels would be
   * hair-thin when the whole picture is in view and as thick as a finger when zoomed in. Each box
   * is a dark dashed line under a coloured one, so that it shows on dark and on light parts alike.
   */
  #drawBoxes(ctx) {
    const ratio = this.#pixelRatio;
    ctx.save();      // the line settings below must not leak into what is drawn next frame
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.setLineDash(BOX_DASH);
    for (const box of this.#boxes) {
      const { x0, y0, x1, y1 } = boxToRect(box, this.#displayScale);
      const from = imageToScreen(this.#view, x0, y0);
      const to = imageToScreen(this.#view, x1, y1);
      if (to.x < 0 || to.y < 0 || from.x > this.#cssWidth || from.y > this.#cssHeight) continue;      // off the screen
      const rect = [from.x, from.y, to.x - from.x, to.y - from.y];

      ctx.lineWidth = BOX_LINE_WIDTH + 2;
      ctx.strokeStyle = BOX_SHADOW;
      ctx.strokeRect(...rect);
      ctx.lineWidth = BOX_LINE_WIDTH;
      ctx.strokeStyle = box.resolved ? BOX_COLORS.done : BOX_COLORS.todo;
      ctx.strokeRect(...rect);
    }
    ctx.restore();
  }
}
