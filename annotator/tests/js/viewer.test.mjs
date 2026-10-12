/**
 * Tests for web/js/viewer.js: the canvas that shows the picture, and what the hands do to it.
 *
 * There is no browser here, so the canvas is a stand-in (`fakeCanvas`): it keeps the listeners the
 * viewer adds, hands out the size the test chose, and writes down every drawing command. The
 * touches are made by sending the viewer the same kind of events the browser would, with a
 * `timeStamp` the test chooses, so a "quick tap" and a "slow press" are exact and never flaky.
 *
 * What they guard are the rules of the global constraints: *only the Pencil paints* (a finger, a
 * palm or the mouse never does), *touch means pan, pinch-zoom or a two-finger-tap undo*, and
 * `?desktop=1` lets the mouse stand in for the Pencil. They also guard what the later steps count
 * on: the events and their payloads, the coordinates being those of the picture, the picture never
 * being lost off the screen, and the picture being drawn crisp and in the right place. Run them
 * with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { fitImage, fitRect, imageToScreen, screenToImage } from "../../web/js/geometry.js";
import { buildLut } from "../../web/js/lut.js";
import { BOX_COLORS, Viewer, isDesktopMode } from "../../web/js/viewer.js";
import { setGlobal } from "./helpers.mjs";

/** Numbers equal for our purposes: floating point sums are not exact. */
const close = (actual, expected, what = "value") =>
  assert.ok(Math.abs(actual - expected) < 1e-6, `${what}: expected ${expected}, got ${actual}`);

// --------------------------------------------------------------------------- the stand-ins

/**
 * A <canvas> for the viewer to work on. `send(type, event)` plays an event to the viewer's
 * listeners; `log` is every call made on the drawing context, and every property set on it, in
 * order, as `["call", name, ...arguments]` and `["set", name, value]`.
 */
function fakeCanvas({ width = 1000, height = 800 } = {}) {
  const handlers = new Map();
  const log = [];
  const captured = [];
  const context = new Proxy({}, {
    get: (target, name) => {
      if (name in target || typeof name === "symbol") return target[name];
      return (...args) => void log.push(["call", name, ...args]);
    },
    set: (target, name, value) => {
      target[name] = value;
      log.push(["set", name, value]);
      return true;
    },
  });
  return {
    clientWidth: width,
    clientHeight: height,
    width: 0,
    height: 0,
    log,
    captured,
    context,
    getContext: () => context,
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    setPointerCapture: (id) => captured.push(id),
    releasePointerCapture() {},
    addEventListener(type, handler) {
      if (!handlers.has(type)) handlers.set(type, new Set());
      handlers.get(type).add(handler);
    },
    removeEventListener(type, handler) {
      handlers.get(type)?.delete(handler);
    },
    listenerCount: () => [...handlers.values()].reduce((sum, set) => sum + set.size, 0),
    /** Play an event; returns it, so a test can ask whether the viewer called preventDefault(). */
    send(type, fields = {}) {
      const event = { type, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...fields };
      for (const handler of [...(handlers.get(type) ?? [])]) handler(event);
      return event;
    },
  };
}

/**
 * Pointer events, as a person's hand makes them. `time` is the event's timeStamp in milliseconds.
 *
 * Like a browser, it marks a finger that comes down on an empty glass as *primary* (`isPrimary:
 * true`) and a finger that comes down beside another as not primary; a Pencil or a mouse is always
 * primary. A test can say otherwise in `extra`: `{isPrimary: true}` for a finger that comes down
 * on a glass the browser thinks empty, after the lift of an earlier finger was lost.
 */
function pointers(canvas) {
  const fingers = new Set();      // the fingers put down and not yet lifted
  const make = (type, kind, id, x, y, time, extra) =>
    canvas.send(type, {
      pointerId: id, pointerType: kind, clientX: x, clientY: y, timeStamp: time, button: 0, pressure: 0.5, ...extra,
    });
  return {
    down: (id, x, y, time, kind = "touch", extra = {}) => {
      const isPrimary = kind !== "touch" || fingers.size === 0;
      if (kind === "touch") fingers.add(id);
      return make("pointerdown", kind, id, x, y, time, { isPrimary, ...extra });
    },
    move: (id, x, y, time, kind = "touch", extra = {}) => make("pointermove", kind, id, x, y, time, extra),
    up: (id, x, y, time, kind = "touch", extra = {}) => {
      if (kind === "touch") fingers.delete(id);
      return make("pointerup", kind, id, x, y, time, extra);
    },
    cancel: (id, time, kind = "touch") => {
      if (kind === "touch") fingers.delete(id);
      return make("pointercancel", kind, id, 0, 0, time, {});
    },
  };
}

/**
 * A viewer on a fake canvas of 1000 x 800 showing a picture of 4000 x 3000. Whole, that picture
 * is shown at scale 0.25 (1000 x 750, centred). See `bareViewer` for `frames`.
 */
function setup(context, { desktop = false, width = 1000, height = 800, picture = { width: 4000, height: 3000 } } = {}) {
  const { canvas, viewer, frames } = bareViewer(context, { desktop, width, height });
  viewer.setImage(picture, 1);
  return { canvas, viewer, hand: pointers(canvas), frames };
}

/**
 * The browser's animation frames, held back: `request` and `cancel` stand in for
 * `requestAnimationFrame` and `cancelAnimationFrame`, `length` is how many frames are waiting, and
 * `run()` runs them, which the browser does about 60 times a second.
 */
function animationFrames() {
  let last = 0;
  const waiting = new Map();
  return {
    request: (callback) => {
      waiting.set(++last, callback);
      return last;
    },
    cancel: (id) => void waiting.delete(id),
    get length() {
      return waiting.size;
    },
    run() {
      const callbacks = [...waiting.values()];
      waiting.clear();
      for (const callback of callbacks) callback(0);
    },
  };
}

/**
 * A viewer that has not been given a picture yet. The animation frames it asks for wait in
 * `frames` until the test runs them. When the test ends the viewer is destroyed first and the
 * stand-ins for the animation frames are taken away after it (a viewer that is leaving cancels the
 * frame it was waiting for).
 */
function bareViewer(context, { width = 1000, height = 800, ...options } = {}) {
  const frames = animationFrames();
  const restores = [
    setGlobal("requestAnimationFrame", frames.request),
    setGlobal("cancelAnimationFrame", frames.cancel),
  ];
  const canvas = fakeCanvas({ width, height });
  const viewer = new Viewer(canvas, { desktop: false, ...options });
  context.after(() => {
    viewer.destroy();
    for (const restore of restores) restore();
  });
  return { canvas, viewer, frames };
}

/** Zoom the viewer to scale 4, with the picture point (2000, 1500) in the middle of the drawing area. */
function zoomedIn(viewer) {
  viewer.zoomToRect({ x0: 1900, y0: 1400, x1: 2100, y1: 1600 }, 0);
  assert.equal(viewer.view.scale, 4);
}

/** Write down the events of the given names. */
function record(viewer, ...names) {
  const events = [];
  for (const name of names) viewer.on(name, (payload) => events.push({ name, payload }));
  return events;
}

// --------------------------------------------------------------------------- ?desktop=1

test("desktop mode is on only for ?desktop=1", () => {
  assert.equal(isDesktopMode("?desktop=1"), true);
  assert.equal(isDesktopMode("?a=b&desktop=1"), true);
  assert.equal(isDesktopMode(""), false);
  assert.equal(isDesktopMode("?desktop=0"), false);
  assert.equal(isDesktopMode("?desktop=true"), false);
  assert.equal(isDesktopMode(), false, "in Node there is no address, so it is off");
});

// --------------------------------------------------------------------------- the picture and its view

test("the picture starts whole and centred in the drawing area", (context) => {
  const { viewer } = setup(context);
  assert.deepEqual(viewer.view, fitImage(4000, 3000, 1000, 800));
});

test("zoomToRect puts the rectangle in the middle with a margin as wide as the rectangle", (context) => {
  const { viewer } = setup(context);
  const rect = { x0: 1900, y0: 1400, x1: 2100, y1: 1600 };

  viewer.zoomToRect(rect);                      // the margin is 1.0 unless said otherwise

  assert.deepEqual(viewer.view, fitRect(rect, 1000, 800, 1.0));
  const middle = imageToScreen(viewer.view, 2000, 1500);
  close(middle.x, 500, "x");
  close(middle.y, 400, "y");
  close(viewer.view.scale, 800 / 600, "scale: the padded rectangle is 600 x 600, so the height of the drawing area decides");
});

test("zoomToRect cannot zoom past the limits, and still centres the rectangle", (context) => {
  const { viewer } = setup(context);

  viewer.zoomToRect({ x0: 2000, y0: 1500, x1: 2002, y1: 1502 }, 0);       // so small it wants scale 400
  assert.equal(viewer.view.scale, 16);
  const small = imageToScreen(viewer.view, 2001, 1501);
  close(small.x, 500, "x");
  close(small.y, 400, "y");

  viewer.zoomToRect({ x0: 0, y0: 0, x1: 4000, y1: 3000 }, 2);             // so large it wants less than the whole
  assert.deepEqual(viewer.view, fitImage(4000, 3000, 1000, 800));
});

test("zoomToRect before the picture has arrived does nothing", (context) => {
  const { viewer } = bareViewer(context);
  assert.doesNotThrow(() => viewer.zoomToRect({ x0: 0, y0: 0, x1: 10, y1: 10 }));
});

test("zoomToRect ignores a rectangle with no area", (context) => {
  const { viewer } = setup(context);
  const before = viewer.view;

  viewer.zoomToRect({ x0: 5, y0: 5, x1: 5, y1: 5 });          // a point
  viewer.zoomToRect({ x0: 5, y0: 5, x1: 5, y1: 90 });         // a line

  assert.deepEqual(viewer.view, before, "the view stays as it was");
});

test("view-changed is announced with the new view, and not when nothing changed", (context) => {
  const { viewer } = setup(context);
  const events = record(viewer, "view-changed");

  viewer.zoomToRect({ x0: 1900, y0: 1400, x1: 2100, y1: 1600 }, 0);
  assert.equal(events.length, 1);
  assert.deepEqual(events[0].payload, viewer.view);

  viewer.zoomToRect({ x0: 1900, y0: 1400, x1: 2100, y1: 1600 }, 0);       // the same again
  assert.equal(events.length, 1);
});

test("the view the viewer shows cannot be changed from outside", (context) => {
  const { viewer } = setup(context);
  const before = viewer.view;
  viewer.view.scale = 99;
  assert.deepEqual(viewer.view, before);
});

test("clientToImage turns a point of the page into a point of the picture", (context) => {
  const { viewer } = setup(context);
  zoomedIn(viewer);
  const point = viewer.clientToImage(500, 400);
  close(point.x, 2000, "x");
  close(point.y, 1500, "y");
});

// --------------------------------------------------------------------------- the size of the drawing area

test("the canvas is sized for the screen's device pixels, so it stays sharp on a Retina iPad", (context) => {
  context.after(setGlobal("devicePixelRatio", 2));
  const { canvas } = setup(context);
  assert.equal(canvas.width, 2000);
  assert.equal(canvas.height, 1600);
});

test("a drawing area that changes shape keeps the whole picture in view if it was whole", (context) => {
  let notify;
  context.after(setGlobal("ResizeObserver", class {
    constructor(callback) { notify = callback; }
    observe() {}
    disconnect() {}
  }));
  const { canvas, viewer } = setup(context);

  canvas.clientWidth = 600;
  canvas.clientHeight = 1000;                          // the iPad is turned
  notify();

  assert.deepEqual(viewer.view, fitImage(4000, 3000, 600, 1000));
});

test("a drawing area that changes shape keeps the same point of the picture in its middle if zoomed", (context) => {
  let notify;
  context.after(setGlobal("ResizeObserver", class {
    constructor(callback) { notify = callback; }
    observe() {}
    disconnect() {}
  }));
  const { canvas, viewer } = setup(context);
  zoomedIn(viewer);

  canvas.clientWidth = 1200;
  canvas.clientHeight = 600;
  notify();

  const middle = screenToImage(viewer.view, 600, 300);
  close(middle.x, 2000, "x");
  close(middle.y, 1500, "y");
  assert.equal(viewer.view.scale, 4, "zoom is kept");
});

// --------------------------------------------------------------------------- one finger: pan

test("one finger drags the picture", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;

  hand.down(1, 500, 400, 0);
  hand.move(1, 520, 400, 10);
  hand.move(1, 560, 430, 20);
  hand.up(1, 560, 430, 30);

  assert.equal(viewer.view.scale, before.scale);
  close(viewer.view.tx, before.tx + 60, "tx");
  close(viewer.view.ty, before.ty + 30, "ty");
});

test("a finger that hardly moves leaves the picture alone", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;

  hand.down(1, 500, 400, 0);
  hand.move(1, 503, 402, 10);
  hand.up(1, 503, 402, 20);

  assert.deepEqual(viewer.view, before);
});

test("a finger can drag a long way but never push the picture out of sight", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);

  hand.down(1, 100, 400, 0);
  hand.move(1, 100 + 90000, 400 + 90000, 10);

  // the drawing area is 1000 x 800, so a strip of 200 (a quarter of the smaller side) stays in view
  assert.equal(viewer.view.tx, 800);
  assert.equal(viewer.view.ty, 600);
});

test("the whole picture, shown whole, does not drift under a finger", (context) => {
  const { viewer, hand } = setup(context);
  const before = viewer.view;

  hand.down(1, 500, 400, 0);
  hand.move(1, 700, 500, 10);

  assert.deepEqual(viewer.view, before);
});

// --------------------------------------------------------------------------- two fingers: pinch and tap

test("two fingers pinch: the picture zooms about the point between them", (context) => {
  const { viewer, hand } = setup(context);
  const before = viewer.view;
  const middle = screenToImage(before, 500, 400);

  hand.down(1, 400, 400, 0);
  hand.down(2, 600, 400, 5);
  hand.move(1, 300, 400, 100);
  hand.move(2, 700, 400, 105);

  close(viewer.view.scale, before.scale * 2, "scale");
  const where = imageToScreen(viewer.view, middle.x, middle.y);
  close(where.x, 500, "x");
  close(where.y, 400, "y");
});

test("a pinch cannot make the picture smaller than the whole of it, or larger than 16 to 1", (context) => {
  const { viewer, hand } = setup(context);
  const whole = viewer.view;

  hand.down(1, 100, 400, 0);
  hand.down(2, 900, 400, 5);
  hand.move(1, 480, 400, 100);
  hand.move(2, 520, 400, 105);                 // fingers brought almost together: wants a tiny scale
  assert.equal(viewer.view.scale, whole.scale);

  hand.move(1, 0, 400, 200);
  hand.move(2, 1000, 400, 205);
  hand.up(1, 0, 400, 300);
  hand.up(2, 1000, 400, 305);
  hand.down(3, 499, 400, 400);
  hand.down(4, 501, 400, 405);
  hand.move(3, 0, 400, 500);
  hand.move(4, 1000, 400, 505);                // fingers 2 apart to 1000 apart: wants 500 times
  assert.equal(viewer.view.scale, 16);
});

test("lifting one finger of a pinch goes on as a pan, without a jump", (context) => {
  const { viewer, hand } = setup(context);
  hand.down(1, 400, 400, 0);
  hand.down(2, 600, 400, 5);
  hand.move(1, 300, 400, 100);
  hand.move(2, 700, 400, 105);
  const pinched = viewer.view;

  hand.up(2, 700, 400, 200);
  assert.deepEqual(viewer.view, pinched, "lifting a finger changes nothing");

  hand.move(1, 330, 440, 300);                 // the finger left on the glass moves (30, 40)
  close(viewer.view.scale, pinched.scale, "scale");
  close(viewer.view.tx, pinched.tx + 30, "tx");
  close(viewer.view.ty, pinched.ty + 40, "ty");
});

test("a quick tap of two fingers is an undo, and the picture stays where it was", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 1000);
  hand.down(2, 600, 400, 1015);
  hand.move(1, 402, 401, 1050);                // a finger rocks a little: still a tap
  hand.up(1, 402, 401, 1120);
  hand.up(2, 600, 400, 1130);

  assert.equal(events.length, 1);
  assert.equal(events[0].name, "undo");
  assert.deepEqual(viewer.view, before);
});

test("two fingers that stay down too long are not an undo", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 0);
  hand.down(2, 600, 400, 15);
  hand.up(1, 400, 400, 200);
  hand.up(2, 600, 400, 301);                   // 301 ms after the first finger came down

  assert.equal(events.length, 0);
});

test("two fingers that move 10 pixels or more are not an undo", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 0);
  hand.down(2, 600, 400, 15);
  hand.move(2, 610, 400, 50);                  // 10 pixels
  hand.up(1, 400, 400, 100);
  hand.up(2, 610, 400, 110);

  assert.equal(events.length, 0);
});

test("two fingers at the limits are an undo: 300 ms and 9 pixels", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 0);
  hand.down(2, 600, 400, 15);
  hand.move(2, 609, 400, 50);
  hand.up(1, 400, 400, 100);
  hand.up(2, 609, 400, 300);

  assert.equal(events.length, 1);
});

test("one finger or three are not an undo", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 0);
  hand.up(1, 400, 400, 80);

  hand.down(1, 300, 400, 1000);
  hand.down(2, 500, 400, 1005);
  hand.down(3, 700, 400, 1010);
  hand.up(3, 700, 400, 1060);
  hand.up(2, 500, 400, 1065);
  hand.up(1, 300, 400, 1070);

  assert.equal(events.length, 0);
});

test("a gesture the system cancels is never an undo", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 0);
  hand.down(2, 600, 400, 15);
  hand.cancel(1, 60);
  hand.cancel(2, 61);

  assert.equal(events.length, 0);
});

test("a finger tap after a finger tap is two gestures: the first one does not leak into the second", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "undo");

  hand.down(1, 400, 400, 0);
  hand.up(1, 400, 400, 50);                     // one finger: no undo
  hand.down(2, 400, 400, 100);
  hand.down(3, 600, 400, 110);
  hand.up(2, 400, 400, 160);
  hand.up(3, 600, 400, 170);                    // two fingers, quickly: an undo

  assert.equal(events.length, 1);
});

// --------------------------------------------------------------------------- the Pencil

test("the Pencil gives pen-down, pen-move and pen-up with the point in picture coordinates", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);                                  // the picture point (2000, 1500) is at (500, 400)
  const events = record(viewer, "pen-down", "pen-move", "pen-up");

  const down = hand.down(1, 500, 400, 0, "pen", { pressure: 0.7 });
  const move = hand.move(1, 540, 480, 10, "pen", { pressure: 0.9 });
  const up = hand.up(1, 540, 480, 20, "pen", { pressure: 0 });

  assert.deepEqual(events.map((e) => e.name), ["pen-down", "pen-move", "pen-up"]);
  close(events[0].payload.x, 2000, "down x");
  close(events[0].payload.y, 1500, "down y");
  close(events[1].payload.x, 2010, "move x");           // 40 screen pixels = 10 picture pixels
  close(events[1].payload.y, 1520, "move y");
  assert.equal(events[0].payload.event, down, "the browser's own event comes along (pressure, coalesced events)");
  assert.equal(events[1].payload.event, move);
  assert.equal(events[2].payload.event, up);
  assert.equal(events[0].payload.event.pressure, 0.7);
});

test("the Pencil only draws, it does not move the picture", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;

  hand.down(1, 500, 400, 0, "pen");
  hand.move(1, 700, 600, 10, "pen");
  hand.up(1, 700, 600, 20, "pen");

  assert.deepEqual(viewer.view, before);
});

test("a short touch of the Pencil that does not move is a pen-tap, after pen-down and pen-up", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.down(1, 500, 400, 5000, "pen");
  hand.up(1, 502, 401, 5120, "pen");

  assert.deepEqual(events.map((e) => e.name), ["pen-down", "pen-up", "pen-tap"]);
  close(events[2].payload.x, 2000.5, "tap x");        // where the Pencil was lifted: 2 px right = 0.5 picture px
  close(events[2].payload.y, 1500.25, "tap y");
});

test("a Pencil stroke that moves 10 pixels or lasts over 300 ms is not a tap", (context) => {
  const { viewer, hand } = setup(context);
  const taps = record(viewer, "pen-tap");

  hand.down(1, 500, 400, 0, "pen");
  hand.move(1, 510, 400, 20, "pen");                 // 10 pixels
  hand.up(1, 500, 400, 60, "pen");                   // (back where it began, but it moved)

  hand.down(1, 500, 400, 1000, "pen");
  hand.up(1, 500, 400, 1301, "pen");                 // 301 ms, not moving

  assert.equal(taps.length, 0);

  hand.down(1, 500, 400, 2000, "pen");
  hand.up(1, 500, 400, 2300, "pen");                 // 300 ms exactly
  assert.equal(taps.length, 1);
});

test("a Pencil stroke the system cancels ends like a lift, so no stroke is left open, and is no tap", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.down(1, 500, 400, 0, "pen");
  hand.move(1, 540, 480, 10, "pen");
  hand.cancel(1, 20, "pen");

  assert.deepEqual(events.map((e) => e.name), ["pen-down", "pen-move", "pen-up"]);
  close(events[2].payload.x, 2010, "it ends where the Pencil last was, not at the 0, 0 of a cancel");
  close(events[2].payload.y, 1520, "y");
});

test("a Pencil that comes down again, its last lift never reported, ends the old stroke first", (context) => {
  // Safari can lose a pointerup. A stroke left open would be joined by a straight line to the next one.
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.down(1, 500, 400, 0, "pen");
  hand.move(1, 540, 480, 10, "pen");
  hand.down(2, 300, 300, 5000, "pen");                 // a new touch of the Pencil: the lift was lost
  hand.up(2, 300, 300, 5600, "pen");

  assert.deepEqual(events.map((e) => e.name), ["pen-down", "pen-move", "pen-up", "pen-down", "pen-up"]);
  close(events[2].payload.x, 2010, "the old stroke ends where the Pencil last was: x");
  close(events[2].payload.y, 1520, "y");
  close(events[3].payload.x, 1950, "and the new stroke begins where the Pencil touched: x");
  close(events[3].payload.y, 1475, "y");
});

test("a first finger on an empty glass forgets fingers whose lift was never reported", (context) => {
  // The finger's twin of the test above. Safari can lose a pointerup or a pointercancel; a finger
  // left in the list would be half of a phantom pinch for ever (only a reload would end it).
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;

  hand.down(1, 100, 100, 0);                                       // its lift is lost: no up, no cancel
  hand.down(2, 500, 400, 5000, "touch", { isPrimary: true });      // a finger on a glass the browser says is empty
  hand.move(2, 560, 430, 5050);

  assert.equal(viewer.view.scale, before.scale, "one finger pans, it does not zoom");
  close(viewer.view.tx, before.tx + 60, "tx");
  close(viewer.view.ty, before.ty + 30, "ty");
});

test("the forgotten finger is also gone from the tap: the next two-finger tap is still an undo", (context) => {
  const { viewer, hand } = setup(context);
  const undo = record(viewer, "undo");

  hand.down(1, 100, 100, 0);                                       // its lift is lost
  hand.down(2, 400, 400, 5000, "touch", { isPrimary: true });      // a new gesture begins
  hand.down(3, 600, 400, 5015);
  hand.up(2, 400, 400, 5100);
  hand.up(3, 600, 400, 5110);

  assert.equal(undo.length, 1, "two fingers in 110 ms, not three");
});

test("a finger that is not primary joins the fingers already on the glass: a pinch is still a pinch", (context) => {
  const { viewer, hand } = setup(context);
  const before = viewer.view;

  hand.down(1, 400, 400, 0, "touch", { isPrimary: true });
  hand.down(2, 600, 400, 5, "touch", { isPrimary: false });
  hand.move(1, 300, 400, 100);
  hand.move(2, 700, 400, 105);

  close(viewer.view.scale, before.scale * 2, "the two fingers pinch");
});

test("a Pencil hovering above the glass gives no events", (context) => {
  const { viewer, hand } = setup(context);
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.move(1, 500, 400, 0, "pen");
  hand.move(1, 510, 400, 10, "pen");

  assert.equal(events.length, 0);
});

test("the viewer keeps hold of the Pencil, so a stroke that leaves the canvas still ends where it should", (context) => {
  const { canvas, hand } = setup(context);
  hand.down(7, 500, 400, 0, "pen");
  hand.down(8, 300, 400, 10);
  assert.deepEqual(canvas.captured, [7, 8]);
});

test("a finger never paints: it gives no pen events", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.down(1, 500, 400, 0);
  hand.move(1, 600, 400, 10);
  hand.up(1, 600, 400, 20);

  assert.equal(events.length, 0);
});

test("a palm that rests on the glass while the Pencil is down does not move the picture", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;

  hand.down(1, 500, 400, 0, "pen");
  hand.down(2, 300, 700, 5);                        // the palm
  hand.move(2, 100, 100, 50);
  hand.up(2, 100, 100, 100);
  hand.up(1, 500, 400, 150, "pen");

  assert.deepEqual(viewer.view, before);
});

test("a touch already going on is dropped when the Pencil comes down", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;
  const undo = record(viewer, "undo");

  hand.down(2, 300, 700, 0);                        // a hand rests, then the Pencil comes down
  hand.down(1, 500, 400, 10, "pen");
  hand.move(2, 100, 100, 50);                       // the resting hand slips
  hand.up(2, 100, 100, 100);
  hand.up(1, 500, 400, 150, "pen");

  assert.deepEqual(viewer.view, before);
  assert.equal(undo.length, 0);
});

test("after the Pencil is up, fingers work again", (context) => {
  const { viewer, hand } = setup(context);
  zoomedIn(viewer);
  const before = viewer.view;

  hand.down(1, 500, 400, 0, "pen");
  hand.up(1, 500, 400, 50, "pen");
  hand.down(2, 500, 400, 100);
  hand.move(2, 560, 400, 150);

  close(viewer.view.tx, before.tx + 60, "tx");
});

// --------------------------------------------------------------------------- the mouse (?desktop=1)

test("without ?desktop=1 the mouse does nothing: only the Pencil paints and only fingers move", (context) => {
  const { viewer, hand, canvas } = setup(context, { desktop: false });
  zoomedIn(viewer);
  const before = viewer.view;
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.down(1, 500, 400, 0, "mouse", { button: 0 });
  hand.move(1, 600, 450, 10, "mouse");
  hand.up(1, 600, 450, 20, "mouse");
  hand.down(2, 500, 400, 100, "mouse", { button: 2 });
  hand.move(2, 700, 500, 110, "mouse");
  hand.up(2, 700, 500, 120, "mouse", { button: 2 });
  const wheel = canvas.send("wheel", { clientX: 500, clientY: 400, deltaY: -300, deltaMode: 0 });

  assert.equal(events.length, 0);
  assert.deepEqual(viewer.view, before);
  assert.equal(wheel.defaultPrevented, false);
});

test("with ?desktop=1 the left button of the mouse acts as the Pencil", (context) => {
  const { viewer, hand } = setup(context, { desktop: true });
  zoomedIn(viewer);
  const before = viewer.view;
  const events = record(viewer, "pen-down", "pen-move", "pen-up", "pen-tap");

  hand.down(1, 500, 400, 0, "mouse", { button: 0 });
  hand.move(1, 540, 480, 10, "mouse");
  hand.up(1, 540, 480, 20, "mouse", { button: 0 });

  assert.deepEqual(events.map((e) => e.name), ["pen-down", "pen-move", "pen-up"]);
  close(events[0].payload.x, 2000, "x");
  close(events[1].payload.y, 1520, "y");
  assert.deepEqual(viewer.view, before);
});

test("with ?desktop=1 a click is a pen-tap", (context) => {
  const { viewer, hand } = setup(context, { desktop: true });
  const taps = record(viewer, "pen-tap");

  hand.down(1, 500, 400, 0, "mouse", { button: 0 });
  hand.up(1, 500, 400, 90, "mouse", { button: 0 });

  assert.equal(taps.length, 1);
});

test("with ?desktop=1 the wheel zooms about the pointer", (context) => {
  const { viewer, canvas } = setup(context, { desktop: true });
  zoomedIn(viewer);
  const before = viewer.view;
  const under = screenToImage(before, 700, 300);

  const wheel = canvas.send("wheel", { clientX: 700, clientY: 300, deltaY: -100, deltaMode: 0 });

  assert.ok(viewer.view.scale > before.scale, "a turn of the wheel away from the person zooms in");
  const after = screenToImage(viewer.view, 700, 300);
  close(after.x, under.x, "the point under the pointer: x");
  close(after.y, under.y, "the point under the pointer: y");
  assert.equal(wheel.defaultPrevented, true, "the page must not scroll or zoom itself");

  const mid = viewer.view.scale;
  canvas.send("wheel", { clientX: 700, clientY: 300, deltaY: 100, deltaMode: 0 });
  assert.ok(viewer.view.scale < mid, "and the other way zooms out");
});

test("the wheel stops at the largest scale and at the whole picture", (context) => {
  const { viewer, canvas } = setup(context, { desktop: true });

  for (let turn = 0; turn < 60; turn++) canvas.send("wheel", { clientX: 500, clientY: 400, deltaY: -400, deltaMode: 0 });
  assert.equal(viewer.view.scale, 16);

  for (let turn = 0; turn < 60; turn++) canvas.send("wheel", { clientX: 500, clientY: 400, deltaY: 400, deltaMode: 0 });
  assert.deepEqual(viewer.view, fitImage(4000, 3000, 1000, 800));
});

test("with ?desktop=1 a drag with the right button pans, and the context menu stays shut", (context) => {
  const { viewer, hand, canvas } = setup(context, { desktop: true });
  zoomedIn(viewer);
  const before = viewer.view;
  const events = record(viewer, "pen-down", "pen-move", "pen-up");

  const menu = canvas.send("contextmenu");
  hand.down(7, 500, 400, 0, "mouse", { button: 2 });
  hand.move(7, 560, 430, 10, "mouse");
  hand.up(7, 560, 430, 20, "mouse", { button: 2 });

  assert.equal(menu.defaultPrevented, true);
  assert.equal(events.length, 0, "a right-drag is not drawing");
  close(viewer.view.tx, before.tx + 60, "tx");
  close(viewer.view.ty, before.ty + 30, "ty");
});

// --------------------------------------------------------------------------- the events

test("on() refuses an event the viewer does not have, so a misspelling is not silent", (context) => {
  const { viewer } = setup(context);
  assert.throws(() => viewer.on("penDown", () => {}), /penDown/);
});

test("on() gives back a function that stops the listening", (context) => {
  const { viewer } = setup(context);
  const events = [];
  const stop = viewer.on("view-changed", () => events.push("seen"));

  viewer.zoomToRect({ x0: 1900, y0: 1400, x1: 2100, y1: 1600 }, 0);
  stop();
  viewer.zoomToRect({ x0: 100, y0: 100, x1: 300, y1: 300 }, 0);

  assert.deepEqual(events, ["seen"]);
});

test("a listener that fails does not stop the others, or the viewer", (context) => {
  const { viewer, hand } = setup(context);
  const errors = [];
  context.mock.method(console, "error", (...args) => errors.push(args));
  const seen = [];
  viewer.on("pen-down", () => { throw new Error("a bug in a later step"); });
  viewer.on("pen-down", () => seen.push("second"));

  hand.down(1, 500, 400, 0, "pen");
  hand.up(1, 500, 400, 50, "pen");
  hand.down(1, 500, 400, 100, "pen");

  assert.deepEqual(seen, ["second", "second"]);
  assert.equal(errors.length, 2, "told on the console each time");
});

// --------------------------------------------------------------------------- drawing

test("the picture is drawn once per animation frame, however many times the view changed", (context) => {
  const { viewer, frames } = setup(context);
  frames.run();                                   // (the first frame, asked for by setImage)

  viewer.zoomToRect({ x0: 1900, y0: 1400, x1: 2100, y1: 1600 }, 0);
  viewer.zoomToRect({ x0: 100, y0: 100, x1: 300, y1: 300 }, 0);
  viewer.zoomToRect({ x0: 500, y0: 500, x1: 900, y1: 900 }, 0);

  assert.equal(frames.length, 1);
  frames.run();
  assert.equal(frames.length, 0);
  viewer.requestRender();
  assert.equal(frames.length, 1, "and the next change asks again");
});

test("the picture is drawn where the view puts it, in device pixels", (context) => {
  context.after(setGlobal("devicePixelRatio", 2));
  const { viewer, canvas, frames } = setup(context);
  zoomedIn(viewer);
  canvas.log.length = 0;

  frames.run();

  const view = viewer.view;
  const transform = canvas.log.find((entry) => entry[0] === "call" && entry[1] === "setTransform" && entry[2] === 2 * view.scale);
  assert.deepEqual(transform.slice(2), [2 * view.scale, 0, 0, 2 * view.scale, 2 * view.tx, 2 * view.ty]);
  const draw = canvas.log.find((entry) => entry[1] === "drawImage");
  assert.deepEqual(draw.slice(2), [{ width: 4000, height: 3000 }, 0, 0]);
});

test("from a zoom of 2 up the pixels are drawn as squares, below it they are smoothed", (context) => {
  const { viewer, canvas, frames } = setup(context);
  const smoothing = () => {
    frames.run();
    return canvas.log.findLast((entry) => entry[0] === "set" && entry[1] === "imageSmoothingEnabled")[2];
  };

  assert.equal(smoothing(), true, "the whole picture, at 0.25");

  viewer.zoomToRect({ x0: 1700, y0: 1200, x1: 2300, y1: 1800 }, 0);           // 1000/600: a scale of 1.33
  assert.equal(smoothing(), true);

  viewer.zoomToRect({ x0: 1900, y0: 1400, x1: 2100, y1: 1600 }, 0);           // a scale of 4
  assert.equal(smoothing(), false, "real pixels, as the dentist wants to see them");

  viewer.zoomToRect({ x0: 1750, y0: 1300, x1: 2250, y1: 1700 }, 0);           // a scale of exactly 2
  assert.equal(viewer.view.scale, 2);
  assert.equal(smoothing(), false);
});

// --------------------------------------------------------------------------- the boxes

/** The boxes drawn in the last frame, as {color, rect: [x, y, width, height]}, in screen pixels. */
function drawnBoxes(canvas) {
  const boxes = [];
  let color = null;
  let dashed = false;
  for (const entry of canvas.log) {
    if (entry[0] === "set" && entry[1] === "strokeStyle") color = entry[2];
    if (entry[0] === "call" && entry[1] === "setLineDash") dashed = entry[2].length > 0;
    if (entry[0] === "call" && entry[1] === "strokeRect") boxes.push({ color, dashed, rect: entry.slice(2) });
  }
  return boxes;
}

const box = (id, xmin, ymin, xmax, ymax, resolved = false) =>
  ({ box_id: id, xmin, ymin, xmax, ymax, decision: null, linked_annotations: [], resolved });

test("boxes are drawn dashed, in the display image's pixels, and green when resolved", (context) => {
  const { viewer, canvas, frames } = setup(context, { picture: { width: 2000, height: 1500 } });
  viewer.setImage({ width: 2000, height: 1500 }, 0.5);        // the original was twice as large
  viewer.setBoxes([box("a", 200, 400, 600, 800), box("b", 1000, 400, 1200, 800, true)]);
  const view = viewer.view;
  canvas.log.length = 0;

  frames.run();

  const drawn = drawnBoxes(canvas);
  const open = drawn.filter((b) => b.color === BOX_COLORS.todo);
  const done = drawn.filter((b) => b.color === BOX_COLORS.done);
  assert.equal(open.length, 1);
  assert.equal(done.length, 1);
  assert.ok(drawn.every((b) => b.dashed), "dashed");
  const first = imageToScreen(view, 100, 200);                        // (200, 400) of the original, halved
  assert.deepEqual(open[0].rect.map((n) => Math.round(n * 1000) / 1000),
    [first.x, first.y, 200 * view.scale, 200 * view.scale].map((n) => Math.round(n * 1000) / 1000));
  assert.notEqual(BOX_COLORS.todo, BOX_COLORS.done);
});

test("the boxes can be hidden and shown again", (context) => {
  const { viewer, canvas, frames } = setup(context);
  viewer.setBoxes([box("a", 1000, 1000, 1400, 1400)]);

  viewer.setBoxesVisible(false);
  canvas.log.length = 0;
  frames.run();
  assert.equal(drawnBoxes(canvas).length, 0);

  viewer.setBoxesVisible(true);
  canvas.log.length = 0;
  frames.run();
  assert.ok(drawnBoxes(canvas).length > 0);
});

test("a box far outside the drawing area is not drawn", (context) => {
  const { viewer, canvas, frames } = setup(context);
  zoomedIn(viewer);                                                  // looking at (2000, 1500) at scale 4
  viewer.setBoxes([box("far", 100, 100, 300, 300)]);
  canvas.log.length = 0;

  frames.run();

  assert.equal(drawnBoxes(canvas).length, 0);
});

// --------------------------------------------------------------------------- what the later steps draw

test("the overlay renderer draws over the picture, in the picture's own coordinates", (context) => {
  const { viewer, canvas, frames } = setup(context);
  const calls = [];
  viewer.setOverlayRenderer((ctx, view) => {
    calls.push({ view, transform: canvas.log.findLast((e) => e[1] === "setTransform") });
  });
  canvas.log.length = 0;

  frames.run();

  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].view, viewer.view);
  const { scale, tx, ty } = viewer.view;
  assert.deepEqual(calls[0].transform.slice(2), [scale, 0, 0, scale, tx, ty], "one unit is one picture pixel");

  viewer.setOverlayRenderer(null);
  frames.run();
  viewer.requestRender();
  frames.run();
  assert.equal(calls.length, 1, "removed: not called again");
});

test("an overlay that fails does not take the picture down with it", (context) => {
  const { viewer, canvas, frames } = setup(context);
  context.mock.method(console, "error", () => {});
  viewer.setOverlayRenderer(() => { throw new Error("a bug in a later step"); });
  viewer.setBoxes([box("a", 1000, 1000, 1400, 1400)]);
  canvas.log.length = 0;

  assert.doesNotThrow(() => frames.run());
  assert.ok(drawnBoxes(canvas).length > 0, "the boxes after it are still drawn");
});

// --------------------------------------------------------------------------- adjustments

/**
 * What the viewer needs to adjust a picture of 2 x 1 pixels: a `document` that makes canvases, and
 * an `ImageData`. The picture is a dark grey pixel (64) and a light grey one (192).
 */
function adjustableWorld(context) {
  const isPut = (entry) => entry[0] === "call" && entry[1] === "putImageData";
  const pixels = new Uint8ClampedArray([64, 64, 64, 255, 192, 192, 192, 255]);
  const made = [];
  context.after(setGlobal("document", {
    createElement: (tag) => {
      assert.equal(tag, "canvas");
      const canvas = fakeCanvas({ width: 0, height: 0 });
      canvas.context.getImageData = () => ({ data: pixels.slice() });
      // (the viewer fills the same ImageData on every pass, so what is written down is a copy of it)
      canvas.context.putImageData = (imageData, x, y) =>
        canvas.log.push(["call", "putImageData", { ...imageData, data: imageData.data.slice() }, x, y]);
      made.push(canvas);
      return canvas;
    },
  }));
  context.after(setGlobal("ImageData", class {
    constructor(width, height) {
      this.width = width;
      this.height = height;
      this.data = new Uint8ClampedArray(width * height * 4);
    }
  }));
  return {
    made,
    /** Every pass so far: the ImageData that was put on a canvas. */
    passes: () => made.flatMap((c) => c.log.filter(isPut)).map((entry) => entry[2]),
    /** The canvas that holds the adjusted copy of the picture (the last one that was put pixels on). */
    adjusted: () => made.findLast((c) => c.log.some(isPut)),
  };
}

/** What the picture of `adjustableWorld` becomes under some adjustments, as RGBA numbers. */
function adjusted(settings) {
  const lut = buildLut(settings);
  return [lut[64], lut[64], lut[64], 255, lut[192], lut[192], lut[192], 255];
}

test("a drag of the slider makes one pass over the pixels, 100 ms after the last event", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer } = setup(context, { picture: { width: 2, height: 1 } });

  for (const contrast of [1.1, 1.2, 1.3, 1.4, 1.5]) {        // an event every 40 ms, as a finger drags
    viewer.setAdjustments({ contrast });
    context.mock.timers.tick(40);
  }
  assert.equal(world.passes().length, 0, "the finger is still moving: nothing yet");

  context.mock.timers.tick(59);                              // 99 ms after the last event
  assert.equal(world.passes().length, 0);
  context.mock.timers.tick(1);                               // 100 ms
  assert.equal(world.passes().length, 1, "one pass for the whole drag");
  assert.deepEqual([...world.passes()[0].data], adjusted({ contrast: 1.5 }), "with the last value");
});

test("every pass reads the original pixels, not the result of the one before", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer } = setup(context, { picture: { width: 2, height: 1 } });

  viewer.setAdjustments({ invert: true });
  context.mock.timers.tick(100);
  viewer.setAdjustments({ brightness: 0.2 });                // the invert is taken off, not piled on
  context.mock.timers.tick(100);

  assert.equal(world.passes().length, 2);
  assert.deepEqual([...world.passes()[0].data], adjusted({ invert: true }));
  assert.deepEqual([...world.passes()[1].data], adjusted({ brightness: 0.2 }));
});

test("the adjusted picture is what gets drawn, and the plain one again when the adjustments are removed", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer, canvas, frames } = setup(context, { picture: { width: 2, height: 1 } });
  const drawnSource = () => {
    canvas.log.length = 0;
    viewer.requestRender();
    frames.run();
    return canvas.log.find((entry) => entry[1] === "drawImage")[2];
  };
  assert.deepEqual(drawnSource(), { width: 2, height: 1 }, "at first: the picture as it came");

  viewer.setAdjustments({ invert: true });
  context.mock.timers.tick(100);
  assert.equal(drawnSource(), world.adjusted(), "inverted: the canvas with the adjusted pixels");

  viewer.setAdjustments({});
  context.mock.timers.tick(100);
  assert.deepEqual(drawnSource(), { width: 2, height: 1 }, "back to the picture as it came");
});

test("adjustments that change nothing cost no pass at all", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer } = setup(context, { picture: { width: 2, height: 1 } });

  viewer.setAdjustments({ brightness: 0, contrast: 1, gamma: 1, invert: false });
  context.mock.timers.tick(500);

  assert.equal(world.passes().length, 0);
  assert.equal(world.made.length, 0, "not even a canvas was made");
});

test("adjustments given before the picture are applied as it arrives, without waiting", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer } = bareViewer(context);

  viewer.setAdjustments({ invert: true });         // what was left on last time, read from storage
  context.mock.timers.tick(500);
  assert.equal(world.passes().length, 0, "no picture yet: nothing to adjust");

  viewer.setImage({ width: 2, height: 1 }, 1);

  assert.equal(world.passes().length, 1, "no waiting, so no flash of the plain picture first");
});

test("a new picture drops the adjusted copy of the old one", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer } = setup(context, { picture: { width: 2, height: 1 } });
  viewer.setAdjustments({ invert: true });
  context.mock.timers.tick(100);
  const first = world.adjusted();

  viewer.setImage({ width: 2, height: 1 }, 1);

  assert.equal(first.width, 0, "the memory of the old copy is given back");
  assert.equal(world.passes().length, 2, "and the new picture is adjusted too");
});

// --------------------------------------------------------------------------- leaving

test("destroy removes every listener, stops the timers and gives the memory back", (context) => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const world = adjustableWorld(context);
  const { viewer, canvas, hand, frames } = setup(context, { picture: { width: 2, height: 1 } });
  viewer.setAdjustments({ invert: true });
  context.mock.timers.tick(100);
  const copy = world.adjusted();
  viewer.setAdjustments({ invert: false, contrast: 2 });                 // a pass is waiting
  const seen = record(viewer, "pen-down", "view-changed");
  assert.ok(canvas.listenerCount() > 0);

  viewer.destroy();

  assert.equal(canvas.listenerCount(), 0);
  assert.equal(canvas.width, 0, "the canvas gives back its memory");
  assert.equal(copy.width, 0, "so does the adjusted copy");
  const passesBefore = world.passes().length;
  context.mock.timers.tick(500);
  assert.equal(world.passes().length, passesBefore, "the waiting pass never runs");
  hand.down(1, 500, 400, 0, "pen");
  viewer.requestRender();
  assert.equal(frames.length, 0, "and nothing is drawn");
  assert.equal(seen.length, 0);
  assert.doesNotThrow(() => viewer.destroy(), "leaving twice is harmless");
});
