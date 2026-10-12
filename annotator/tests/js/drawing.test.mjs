/**
 * Tests for web/js/drawing.js: the layer the Pencil draws on (brush, lasso, eraser, undo and redo).
 *
 * There is no canvas in Node, so the layer works on fake canvases with real pixels
 * (fake-canvas.mjs): a brush line paints every pixel within half its width, with none of a
 * browser's smoothing. The tests only use what the image screen uses: the pointer methods, the
 * tools, undo and redo, `isEmpty`, `exportCrop`, `loadMask`, and `render` (to look at what is shown).
 *
 * What they guard: strokes land where the Pencil went (with the in-between points the browser
 * gathers, `getCoalescedEvents`) and are cut at the edge of the picture; the lasso fills on lift,
 * clipped to the picture; undo and redo give back exactly the pixels of before, and keep the last
 * 50 changes; the lift reads nothing from its event (the Viewer may hand it the *next* stroke's
 * touch-down when a lift was lost); a Pencil hovering over the glass paints nothing; the crop that
 * is saved holds the drawn pixels, white on transparent, at the right place. Run them with
 * `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { DrawingLayer } from "../../web/js/drawing.js";
import { FakeCanvas, fakeDocument, readBlob } from "./fake-canvas.mjs";
import { setGlobal } from "./helpers.mjs";

/** The size of the picture in these tests, in display pixels. */
const W = 40;
const H = 30;

/** A layer on fake canvases; the fake document is taken away after the test. */
function setup(t, options = {}) {
  t.after(fakeDocument(setGlobal));
  return new DrawingLayer(W, H, options);
}

/** The PointerEvent of a Pencil that touches the glass with this pressure. */
const press = (pressure = 1) => ({ pressure, buttons: 1 });

/** A stroke through these points: down at the first, a move to each of the others, up at the last. */
function stroke(layer, points, pressure = 1) {
  layer.pointerDown(press(pressure), points[0]);
  for (const point of points.slice(1)) layer.pointerMove(press(pressure), point);
  layer.pointerUp(press(pressure), points.at(-1));
}

/**
 * What the layer shows, drawn by `render` on a canvas of the picture's size at scale 1. Only the
 * drawing itself: the lasso's outline and the ring around the brush, which `render` draws with
 * `stroke` and `fill`, are left out.
 */
function shown(layer) {
  const target = new FakeCanvas(W, H);
  const context = target.getContext("2d");
  context.stroke = () => {};
  context.fill = () => {};
  layer.render(context, { scale: 1, tx: 0, ty: 0 });
  return target;
}

/** How many pixels of a fake canvas are not transparent. */
function countDrawn(canvas) {
  let count = 0;
  for (let i = 3; i < canvas.pixels.length; i += 4) if (canvas.pixels[i] > 0) count += 1;
  return count;
}

// --------------------------------------------------------------------------- the brush

test("the brush paints along the Pencil's path, as wide as the base size at full pressure", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);

  const picture = shown(layer);
  assert.ok(picture.alphaAt(15, 10) > 0, "on the line");
  assert.ok(picture.alphaAt(15, 11) > 0, "1.5 pixels from the line: within half of 4");
  assert.equal(picture.alphaAt(15, 12), 0, "2.5 pixels from the line: beyond half of 4");
  assert.equal(layer.isEmpty(), false);
});

test("a lighter touch draws a thinner line", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 5, y: 10 }, { x: 30, y: 10 }], 0.1);      // 4 x (0.3 + 0.07): 1.48 wide

  const picture = shown(layer);
  assert.ok(picture.alphaAt(15, 10) > 0);
  assert.equal(picture.alphaAt(15, 11), 0, "1.5 pixels from the line is beyond half of 1.48");
});

test("a touch without a move leaves a dot", (t) => {
  const layer = setup(t);
  layer.setBaseSize(6);
  layer.pointerDown(press(), { x: 20, y: 15 });
  layer.pointerUp(press(), { x: 20, y: 15 });

  assert.ok(shown(layer).alphaAt(20, 15) > 0);
  assert.equal(layer.canUndo, true);
});

test("a stroke that runs off the picture is cut at its edge", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: -20, y: 5 }, { x: 5, y: 5 }]);

  const picture = shown(layer);
  assert.ok(picture.alphaAt(0, 5) > 0, "the first column of the picture");
  assert.ok(picture.alphaAt(4, 5) > 0);
  assert.equal(layer.isEmpty(), false);

  // ...and what was cut off is not kept: undoing it leaves the picture empty again
  assert.equal(layer.undo(), true);
  assert.equal(countDrawn(shown(layer)), 0);
});

test("a stroke wholly off the picture changes nothing, and leaves nothing to undo", (t) => {
  const layer = setup(t);
  stroke(layer, [{ x: -60, y: -60 }, { x: -30, y: -40 }]);
  assert.equal(layer.isEmpty(), true);
  assert.equal(layer.canUndo, false);
});

test("the eraser takes paint away where it passes, and only there", (t) => {
  const layer = setup(t);
  layer.setBaseSize(8);
  stroke(layer, [{ x: 5, y: 15 }, { x: 35, y: 15 }]);
  layer.setTool("eraser");
  layer.setBaseSize(4);
  stroke(layer, [{ x: 20, y: 2 }, { x: 20, y: 28 }]);

  const picture = shown(layer);
  assert.equal(picture.alphaAt(20, 15), 0, "where the eraser crossed the line");
  assert.ok(picture.alphaAt(10, 15) > 0, "the line away from the eraser");
});

// --------------------------------------------------------------------------- the Pencil's events

test("the in-between points of a fast stroke are used when the browser gives them (getCoalescedEvents)", (t) => {
  // The page is at scale 2: a point of the page (clientX, clientY) is the picture point (x / 2, y / 2).
  const toImage = (clientX, clientY) => ({ x: clientX / 2, y: clientY / 2 });
  const fast = {
    pressure: 1,
    buttons: 1,
    // the Pencil went down to (20, 25) and back up to (35, 5) between two events
    getCoalescedEvents: () => [
      { clientX: 40, clientY: 50, pressure: 1 },
      { clientX: 70, clientY: 10, pressure: 1 },
    ],
  };
  const withPoints = setup(t, { toImage });
  withPoints.setBaseSize(2);
  withPoints.pointerDown(press(), { x: 5, y: 5 });
  withPoints.pointerMove(fast, { x: 35, y: 5 });
  withPoints.pointerUp(press(), { x: 35, y: 5 });
  assert.ok(shown(withPoints).alphaAt(20, 24) > 0, "the stroke passes through (20, 25)");

  // Without them, the same move is a straight line from (5, 5) to (35, 5).
  const without = new DrawingLayer(W, H, { toImage });
  without.setBaseSize(2);
  without.pointerDown(press(), { x: 5, y: 5 });
  without.pointerMove(press(), { x: 35, y: 5 });
  without.pointerUp(press(), { x: 35, y: 5 });
  assert.equal(shown(without).alphaAt(20, 24), 0);
  assert.ok(shown(without).alphaAt(20, 5) > 0);
});

test("the lift reads nothing from its event, which may be the next stroke's touch-down", (t) => {
  const untouchable = new Proxy({}, {
    get: (target, name) => {
      throw new Error(`the lift read event.${String(name)}`);
    },
  });
  const layer = setup(t);
  for (const tool of ["brush", "lasso", "eraser"]) {
    layer.setTool(tool);
    layer.pointerDown(press(), { x: 5, y: 5 });
    layer.pointerMove(press(), { x: 25, y: 5 });
    layer.pointerMove(press(), { x: 25, y: 20 });
    assert.doesNotThrow(() => layer.pointerUp(untouchable, { x: 25, y: 20 }), tool);
  }
  assert.equal(layer.undo() && layer.undo() && layer.undo(), true, "three strokes were finished");
});

test("a Pencil hovering over the glass paints nothing", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  layer.pointerDown(press(), { x: 5, y: 10 });
  // a hover after a lost lift: no button pressed, no pressure
  assert.equal(layer.pointerMove({ pressure: 0, buttons: 0 }, { x: 30, y: 10 }), false);
  layer.pointerUp(press(), { x: 30, y: 10 });

  const picture = shown(layer);
  assert.ok(picture.alphaAt(5, 10) > 0, "the touch-down's dot");
  assert.equal(picture.alphaAt(20, 10), 0, "nothing along the hover");
});

test("a second touch-down while a stroke is open ends that stroke first", (t) => {
  const layer = setup(t);
  layer.setBaseSize(2);
  layer.pointerDown(press(), { x: 5, y: 5 });
  layer.pointerMove(press(), { x: 15, y: 5 });
  layer.pointerDown(press(), { x: 5, y: 20 });      // its lift was never reported
  layer.pointerMove(press(), { x: 15, y: 20 });
  layer.pointerUp(press(), { x: 15, y: 20 });

  assert.equal(layer.undo(), true);
  assert.ok(shown(layer).alphaAt(10, 5) > 0, "the first stroke is a change of its own");
  assert.equal(shown(layer).alphaAt(10, 20), 0);
  assert.equal(layer.undo(), true);
  assert.equal(countDrawn(shown(layer)), 0);
});

// --------------------------------------------------------------------------- the lasso

test("the lasso fills what it encloses when the Pencil lifts, and nothing before", (t) => {
  const layer = setup(t);
  layer.setTool("lasso");
  layer.pointerDown(press(), { x: 5, y: 5 });
  for (const point of [{ x: 25, y: 5 }, { x: 25, y: 20 }, { x: 5, y: 20 }]) layer.pointerMove(press(), point);
  assert.equal(countDrawn(shown(layer)), 0, "while the outline is being drawn");

  layer.pointerUp(press(), { x: 5, y: 20 });
  const picture = shown(layer);
  assert.equal(picture.alphaAt(15, 12), 255);
  assert.equal(picture.alphaAt(4, 12), 0);
  assert.equal(countDrawn(picture), 20 * 15, "the pixels whose centres are inside: columns 5-24, rows 5-19");
});

test("a lasso that goes off the picture fills up to its edge", (t) => {
  const layer = setup(t);
  layer.setTool("lasso");
  stroke(layer, [{ x: -10, y: -10 }, { x: 10, y: -10 }, { x: 10, y: 10 }, { x: -10, y: 10 }]);

  const picture = shown(layer);
  assert.equal(picture.alphaAt(0, 0), 255);
  assert.equal(picture.alphaAt(10, 10), 0);
  assert.equal(countDrawn(picture), 100, "columns 0-9, rows 0-9");
});

test("a lasso of one point (a tap) fills nothing and leaves nothing to undo", (t) => {
  const layer = setup(t);
  layer.setTool("lasso");
  layer.pointerDown(press(), { x: 12, y: 12 });
  layer.pointerUp(press(), { x: 12, y: 12 });
  assert.equal(layer.isEmpty(), true);
  assert.equal(layer.canUndo, false);
});

// --------------------------------------------------------------------------- undo and redo

test("undo takes the last change away and redo puts it back", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 5, y: 5 }, { x: 15, y: 5 }]);      // A
  stroke(layer, [{ x: 5, y: 20 }, { x: 15, y: 20 }]);    // B
  assert.equal(layer.canUndo, true);
  assert.equal(layer.canRedo, false);

  assert.equal(layer.undo(), true);
  assert.ok(shown(layer).alphaAt(10, 5) > 0, "A stays");
  assert.equal(shown(layer).alphaAt(10, 20), 0, "B is gone");
  assert.equal(layer.canRedo, true);

  assert.equal(layer.redo(), true);
  assert.ok(shown(layer).alphaAt(10, 20) > 0, "B is back");
  assert.equal(layer.redo(), false, "nothing more to redo");
});

test("undoing the eraser brings the paint back", (t) => {
  const layer = setup(t);
  layer.setBaseSize(8);
  stroke(layer, [{ x: 5, y: 15 }, { x: 35, y: 15 }]);
  layer.setTool("eraser");
  stroke(layer, [{ x: 20, y: 2 }, { x: 20, y: 28 }]);
  assert.equal(shown(layer).alphaAt(20, 15), 0);

  layer.undo();
  assert.ok(shown(layer).alphaAt(20, 15) > 0);
});

test("a new stroke after an undo forgets what could have been redone", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 5, y: 5 }, { x: 15, y: 5 }]);      // A
  layer.undo();
  stroke(layer, [{ x: 5, y: 20 }, { x: 15, y: 20 }]);    // B
  assert.equal(layer.redo(), false);
  assert.equal(shown(layer).alphaAt(10, 5), 0, "A does not come back");
});

test("undoing a stroke drawn after an undo does not bring back what was undone", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 5, y: 10 }, { x: 25, y: 10 }]);      // A
  layer.undo();
  stroke(layer, [{ x: 15, y: 2 }, { x: 15, y: 20 }]);      // B, across where A was
  layer.undo();
  assert.equal(countDrawn(shown(layer)), 0, "neither A nor B");
});

test("undoing a stroke drawn after a redo keeps what was redone", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 5, y: 10 }, { x: 25, y: 10 }]);      // A
  layer.undo();
  layer.redo();
  stroke(layer, [{ x: 15, y: 2 }, { x: 15, y: 20 }]);      // B, across A
  layer.undo();
  const picture = shown(layer);
  assert.ok(picture.alphaAt(15, 10) > 0, "A where B crossed it");
  assert.ok(picture.alphaAt(6, 10) > 0, "A away from B");
  assert.equal(picture.alphaAt(15, 18), 0, "B is gone");
});

test("the history keeps the last 50 changes", (t) => {
  const layer = setup(t);
  layer.setBaseSize(2);
  // 60 dots, 12 to a row, far enough apart not to touch: dot i covers the pixels around (x, y)
  const dot = (i) => ({ x: 2 + (i % 12) * 3, y: 2 + Math.floor(i / 12) * 5 });
  for (let i = 0; i < 60; i++) {
    layer.pointerDown(press(), dot(i));
    layer.pointerUp(press(), dot(i));
  }

  let undone = 0;
  while (layer.undo()) undone += 1;
  assert.equal(undone, 50);
  const picture = shown(layer);
  for (let i = 0; i < 10; i++) assert.ok(picture.alphaAt(dot(i).x, dot(i).y) > 0, `dot ${i} is too old to undo`);
  for (let i = 10; i < 60; i++) assert.equal(picture.alphaAt(dot(i).x, dot(i).y), 0, `dot ${i} was undone`);
});

/** A lasso round the 10 x 10 square whose top-left corner is (x0, 5): its undo keeps 10 x 10 x 4 = 400 bytes. */
const square = (x0) => [{ x: x0, y: 5 }, { x: x0 + 10, y: 5 }, { x: x0 + 10, y: 15 }, { x: x0, y: 15 }];

test("the history also keeps no more pixels than its byte budget, dropping the oldest changes first", (t) => {
  const layer = setup(t, { maxHistoryBytes: 800 });      // room for two squares' worth
  layer.setTool("lasso");
  stroke(layer, square(0));
  stroke(layer, square(14));
  stroke(layer, square(28));

  assert.equal(layer.undo(), true);
  assert.equal(layer.undo(), true);
  assert.equal(layer.undo(), false, "the first square was dropped to stay within 800 bytes");
  const picture = shown(layer);
  assert.equal(picture.alphaAt(5, 10), 255, "so it stays");
  assert.equal(picture.alphaAt(19, 10), 0);
  assert.equal(picture.alphaAt(33, 10), 0);
});

test("changes that were undone and then forgotten no longer count against the byte budget", (t) => {
  const layer = setup(t, { maxHistoryBytes: 800 });
  layer.setTool("lasso");
  stroke(layer, square(0));      // A
  stroke(layer, square(14));     // B
  layer.undo();                  // B waits to be redone...
  stroke(layer, square(28));     // ...until a new change forgets it: A and C fill the budget, no more
  assert.equal(layer.undo(), true, "C");
  assert.equal(layer.undo(), true, "A is still there to undo");
  assert.equal(countDrawn(shown(layer)), 0);
});

test("a change larger than the whole byte budget is not kept for undo", (t) => {
  const layer = setup(t, { maxHistoryBytes: 300 });
  layer.setTool("lasso");
  stroke(layer, square(0));
  assert.equal(layer.canUndo, false);
  assert.equal(layer.undo(), false);
  assert.equal(shown(layer).alphaAt(5, 10), 255, "the change itself is made");
});

test("undo in the middle of a stroke ends the stroke and takes it away", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  layer.pointerDown(press(), { x: 5, y: 10 });
  layer.pointerMove(press(), { x: 15, y: 10 });
  assert.equal(layer.undo(), true);
  assert.equal(layer.pointerMove(press(), { x: 30, y: 10 }), false, "the Pencil goes on, but its stroke is over");
  layer.pointerUp(press(), { x: 30, y: 10 });
  assert.equal(countDrawn(shown(layer)), 0);
});

test("changing the tool in the middle of a stroke ends the stroke where it is", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  layer.pointerDown(press(), { x: 5, y: 10 });
  layer.pointerMove(press(), { x: 15, y: 10 });
  layer.setTool("eraser");
  assert.equal(layer.canUndo, true, "the stroke so far is a change of its own");
  layer.pointerMove(press(), { x: 35, y: 10 });
  layer.pointerUp(press(), { x: 35, y: 10 });

  const picture = shown(layer);
  assert.ok(picture.alphaAt(10, 10) > 0);
  assert.equal(picture.alphaAt(30, 10), 0, "neither painted nor erased after the change of tool");
});

test("onChange is told when a change is finished (a stroke, an undo, a redo), not while a stroke is drawn", (t) => {
  let changes = 0;
  const layer = setup(t, { onChange: () => (changes += 1) });
  layer.pointerDown(press(), { x: 5, y: 10 });
  layer.pointerMove(press(), { x: 15, y: 10 });
  assert.equal(changes, 0, "during the stroke");
  layer.pointerUp(press(), { x: 15, y: 10 });
  assert.equal(changes, 1, "at its end");

  layer.undo();
  layer.redo();
  assert.equal(changes, 3);
  layer.redo();      // nothing to redo: nothing changed
  assert.equal(changes, 3);
});

// --------------------------------------------------------------------------- empty, clear

test("isEmpty follows the drawing through undo, redo, erasing and clear", (t) => {
  const layer = setup(t);
  assert.equal(layer.isEmpty(), true, "a new layer");
  layer.setBaseSize(4);
  stroke(layer, [{ x: 10, y: 10 }, { x: 12, y: 10 }]);
  assert.equal(layer.isEmpty(), false);
  layer.undo();
  assert.equal(layer.isEmpty(), true);
  layer.redo();
  assert.equal(layer.isEmpty(), false);

  layer.setTool("eraser");
  layer.setBaseSize(20);
  stroke(layer, [{ x: 11, y: 10 }]);
  assert.equal(layer.isEmpty(), true, "all of it erased");

  layer.setTool("brush");
  stroke(layer, [{ x: 30, y: 20 }]);
  layer.clear();
  assert.equal(layer.isEmpty(), true, "after clear");
  assert.equal(layer.canUndo, false, "clear forgets the history too");
  assert.equal(layer.canRedo, false);
});

test("the tool and the size must be ones the layer knows", (t) => {
  const layer = setup(t);
  assert.throws(() => layer.setTool("pencil"), RangeError);
  assert.throws(() => layer.setBaseSize(0), RangeError);
  assert.throws(() => layer.setBaseSize(Number.NaN), RangeError);
});

// --------------------------------------------------------------------------- what is saved, and loaded

test("exportCrop gives the drawn pixels cut to their box, white on transparent, and where the box is", async (t) => {
  const layer = setup(t);
  layer.setTool("lasso");
  stroke(layer, [{ x: 10, y: 5 }, { x: 20, y: 5 }, { x: 20, y: 15 }, { x: 10, y: 15 }]);

  const crop = await layer.exportCrop();
  assert.equal(crop.offsetX, 10);
  assert.equal(crop.offsetY, 5);
  assert.equal(crop.blob.type, "image/png");
  const picture = await readBlob(crop.blob);
  assert.equal(picture.width, 10);
  assert.equal(picture.height, 10);
  for (let i = 0; i < picture.pixels.length; i += 4) {
    assert.deepEqual([...picture.pixels.subarray(i, i + 4)], [255, 255, 255, 255]);
  }
});

test("exportCrop is null when nothing is drawn, or everything drawn was erased", async (t) => {
  const layer = setup(t);
  assert.equal(await layer.exportCrop(), null);

  layer.setBaseSize(2);
  stroke(layer, [{ x: 10, y: 10 }]);
  layer.setTool("eraser");
  layer.setBaseSize(10);
  stroke(layer, [{ x: 10, y: 10 }]);
  assert.equal(await layer.exportCrop(), null);
});

test("loadMask puts a server mask in place: white is drawn, black is not", (t) => {
  const layer = setup(t);
  const mask = new FakeCanvas(4, 3);
  for (let i = 0; i < mask.pixels.length; i += 4) mask.pixels.set([0, 0, 0, 255], i);      // opaque black
  mask.pixels.set([255, 255, 255, 255], (0 * 4 + 1) * 4);      // white at (1, 0)
  mask.pixels.set([255, 255, 255, 255], (2 * 4 + 3) * 4);      // white at (3, 2)

  layer.loadMask(mask, 6, 7);
  const picture = shown(layer);
  assert.equal(picture.alphaAt(7, 7), 255, "(1, 0) of the mask");
  assert.equal(picture.alphaAt(9, 9), 255, "(3, 2) of the mask");
  assert.equal(countDrawn(picture), 2, "the black of the mask is not drawn");
  assert.equal(layer.isEmpty(), false);
  assert.equal(layer.canUndo, false, "the loaded mask is where the drawing starts, not a change to undo");
});

test("a crop that is loaded back is the drawing that was exported", async (t) => {
  const layer = setup(t);
  layer.setBaseSize(6);
  stroke(layer, [{ x: 8, y: 8 }, { x: 30, y: 22 }]);
  layer.setTool("lasso");
  stroke(layer, [{ x: 2, y: 20 }, { x: 12, y: 20 }, { x: 12, y: 28 }]);

  const crop = await layer.exportCrop();
  const saved = await readBlob(crop.blob);
  const bitmap = new FakeCanvas(saved.width, saved.height);
  bitmap.pixels.set(saved.pixels);
  const restored = new DrawingLayer(W, H);
  restored.loadMask(bitmap, crop.offsetX, crop.offsetY);

  const before = shown(layer);
  const after = shown(restored);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      assert.equal(after.alphaAt(x, y) > 0, before.alphaAt(x, y) > 0, `pixel (${x}, ${y})`);
    }
  }
});

test("loadMask replaces what was drawn, and starts a new history", (t) => {
  const layer = setup(t);
  layer.setBaseSize(4);
  stroke(layer, [{ x: 30, y: 20 }, { x: 35, y: 20 }]);
  const mask = new FakeCanvas(2, 2);
  mask.pixels.fill(255);
  layer.loadMask(mask, 0, 0);

  assert.equal(shown(layer).alphaAt(32, 20), 0, "the earlier stroke is gone");
  assert.equal(countDrawn(shown(layer)), 4);
  assert.equal(layer.undo(), false);
});
