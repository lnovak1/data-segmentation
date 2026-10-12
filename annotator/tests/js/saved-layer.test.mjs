/**
 * Tests for web/js/saved-layer.js: the saved annotations, drawn over the picture in their labels'
 * colours.
 *
 * The layer is given stand-ins: fake canvases (fake-canvas.mjs), a fake `createImageBitmap` that
 * reads the fake canvases' PNGs back, and a `fetchMask` that hands out masks as the server keeps
 * them (white where drawn, black elsewhere, cut to the bbox, in the pixels of the original). What
 * is drawn is read from a recording context: which picture, where, and how opaque.
 *
 * What they guard: a mask is fetched once per version of its annotation; it is tinted with its
 * label's colour and placed at `bbox × display_scale`; it is drawn at 45 % opacity, and while one
 * annotation is selected the others at 35 % of that; a hidden annotation, or the one being drawn
 * again, is not drawn and cannot be tapped; the old version stays on the screen until the new one
 * is in; the smaller annotations lie on top; and something is said (`onChange`) only when what is
 * shown changes. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { FADED_OPACITY, SAVED_OPACITY, SavedLayer, parseColor } from "../../web/js/saved-layer.js";
import { FakeCanvas, fakeDocument, readBlob } from "./fake-canvas.mjs";
import { setGlobal } from "./helpers.mjs";

/** Let the promises that have settled run what waits on them. */
const settle = () => new Promise((resolve) => setImmediate(resolve));

/** A promise that the test resolves when it chooses. */
function later() {
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

/** A mask PNG as the server sends it: "#" white (drawn), "." black, every pixel opaque. */
function serverMask(rows) {
  const canvas = new FakeCanvas(rows[0].length, rows.length);
  rows.forEach((line, y) => {
    [...line].forEach((char, x) => {
      canvas.pixels.set(char === "#" ? [255, 255, 255, 255] : [0, 0, 0, 255], (y * canvas.width + x) * 4);
    });
  });
  return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
}

/** An annotation as the server lists it. */
function annotation(id, { version = 1, bbox = [10, 20, 13, 23], area = 8, color = "#e6194b" } = {}) {
  return { annotation_id: id, version, bbox, area, color, label_id: 1, label_name: "Cárie", unsure: false };
}

/** A ring, 3 x 3 with a hole: the mask of `annotation(...)` unless a test says otherwise. */
const RING = ["###", "#.#", "###"];

/** A context that writes down what is drawn on it, with the opacity at the time. */
function recorder() {
  const calls = [];
  return {
    calls,
    globalAlpha: 1,
    drawImage(canvas, x, y) {
      calls.push({ canvas, x, y, alpha: this.globalAlpha });
    },
  };
}

/** What the layer draws now: one entry per picture, in order. */
function drawn(layer) {
  const ctx = recorder();
  layer.render(ctx, { scale: 1, tx: 0, ty: 0 });
  assert.equal(ctx.globalAlpha, 1, "the opacity is put back after drawing");
  return ctx.calls;
}

/**
 * A layer with stand-ins. `masks` gives the rows of the mask of each annotation (RING if not
 * listed); `fetched` lists the annotations asked for, as "id:version".
 */
function setup(t, { scale = 1, masks = {}, fetchMask } = {}) {
  t.after(fakeDocument(setGlobal));
  t.after(setGlobal("createImageBitmap", async (blob) => {
    const picture = await readBlob(blob);
    const bitmap = new FakeCanvas(picture.width, picture.height);
    bitmap.pixels.set(picture.pixels);
    return bitmap;
  }));
  const fetched = [];
  let changes = 0;
  const layer = new SavedLayer({
    scale,
    fetchMask: fetchMask ?? ((a) => {
      fetched.push(`${a.annotation_id}:${a.version}`);
      return serverMask(masks[a.annotation_id] ?? RING);
    }),
    onChange: () => {
      changes += 1;
    },
  });
  t.after(() => layer.destroy());
  return { layer, fetched, changes: () => changes };
}

/** The colour and opacity of a pixel of a drawn picture. */
function pixel(canvas, x, y) {
  const at = (y * canvas.width + x) * 4;
  return [...canvas.pixels.subarray(at, at + 4)];
}

// --------------------------------------------------------------------------- colours

test("a label colour is read from the server's #rrggbb", () => {
  assert.deepEqual(parseColor("#e6194b"), [230, 25, 75]);
  assert.deepEqual(parseColor("#000075"), [0, 0, 117]);
  assert.deepEqual(parseColor("#FFFFFF"), [255, 255, 255]);
});

test("a colour that cannot be read is shown in a colour that stands out, not black", () => {
  for (const text of [undefined, null, "", "red", "#12345", "#gggggg"]) {
    assert.deepEqual(parseColor(text), [255, 0, 255], String(text));
  }
});

// --------------------------------------------------------------------------- fetching and tinting

test("each mask is fetched once per version, tinted with its label colour and drawn at its bbox", async (t) => {
  const { layer, fetched } = setup(t);
  layer.setAnnotations([annotation(1)]);
  await layer.whenReady(1);

  const [only] = drawn(layer);
  assert.equal(only.x, 10);
  assert.equal(only.y, 20);
  assert.equal(only.alpha, SAVED_OPACITY);
  assert.equal(SAVED_OPACITY, 0.45);
  assert.equal(only.canvas.width, 3);
  assert.deepEqual(pixel(only.canvas, 0, 0), [230, 25, 75, 255], "drawn: the label colour, opaque");
  assert.deepEqual(pixel(only.canvas, 1, 1), [0, 0, 0, 0], "the hole: transparent, the picture shows through");

  layer.setAnnotations([annotation(1)]);                  // the same version again
  await settle();
  assert.deepEqual(fetched, ["1:1"]);
  layer.setAnnotations([annotation(1, { version: 2 })]);  // a new version: a new mask
  await layer.whenReady(1);
  assert.deepEqual(fetched, ["1:1", "1:2"]);
});

test("on a shrunk picture the mask is placed at bbox × display_scale, at the display size", async (t) => {
  const square = ["####", "####", "####", "####"];
  const { layer } = setup(t, { scale: 0.5, masks: { 1: square } });
  layer.setAnnotations([annotation(1, { bbox: [20, 40, 24, 44], area: 16 })]);
  await layer.whenReady(1);

  const [only] = drawn(layer);
  assert.deepEqual([only.x, only.y, only.canvas.width, only.canvas.height], [10, 20, 2, 2]);
  assert.deepEqual(pixel(only.canvas, 1, 1), [230, 25, 75, 255]);
});

test("an annotation that is no longer listed is no longer drawn", async (t) => {
  const { layer } = setup(t);
  layer.setAnnotations([annotation(1), annotation(2, { bbox: [0, 0, 3, 3] })]);
  await Promise.all([layer.whenReady(1), layer.whenReady(2)]);
  layer.setAnnotations([annotation(2, { bbox: [0, 0, 3, 3] })]);
  assert.deepEqual(drawn(layer).map((call) => call.x), [0]);
});

test("until the new version's mask is in, the old one stays on the screen", async (t) => {
  const second = later();
  let calls = 0;
  const { layer } = setup(t, {
    fetchMask: () => (++calls === 1 ? serverMask(RING) : second.promise),
  });
  layer.setAnnotations([annotation(1, { color: "#e6194b" })]);
  await layer.whenReady(1);
  layer.setAnnotations([annotation(1, { version: 2, color: "#3cb44b" })]);      // relabelled: green
  await settle();
  assert.deepEqual(pixel(drawn(layer)[0].canvas, 0, 0), [230, 25, 75, 255], "still the old one, not nothing");

  second.resolve(await serverMask(RING));
  await layer.whenReady(1);
  assert.deepEqual(pixel(drawn(layer)[0].canvas, 0, 0), [60, 180, 75, 255]);
});

test("a mask that cannot be fetched is not drawn, and is asked for again with the next list", async (t) => {
  t.mock.method(console, "warn", () => {});
  let fail = true;
  const { layer } = setup(t, {
    fetchMask: async () => {
      if (fail) throw new Error("the Wi-Fi dropped");
      return serverMask(RING);
    },
  });
  layer.setAnnotations([annotation(1)]);
  await layer.whenReady(1);
  assert.deepEqual(drawn(layer), []);

  fail = false;
  layer.setAnnotations([annotation(1)]);
  await layer.whenReady(1);
  assert.equal(drawn(layer).length, 1);
});

// --------------------------------------------------------------------------- what is drawn, and how

test("with an annotation selected, it keeps the full tint and the others drop to 35 % of it", async (t) => {
  const { layer } = setup(t);
  layer.setAnnotations([annotation(1), annotation(2, { bbox: [0, 0, 3, 3] })]);
  await Promise.all([layer.whenReady(1), layer.whenReady(2)]);

  layer.select(2);
  const alphaAt = Object.fromEntries(drawn(layer).map((call) => [call.x, call.alpha]));
  assert.equal(FADED_OPACITY, 0.35);
  assert.equal(alphaAt[0], SAVED_OPACITY, "the selected one");
  assert.ok(Math.abs(alphaAt[10] - SAVED_OPACITY * FADED_OPACITY) < 1e-12, "the other one");

  layer.select(null);
  assert.ok(drawn(layer).every((call) => call.alpha === SAVED_OPACITY));
});

test("a hidden annotation is not drawn and cannot be tapped; shown again, it is both", async (t) => {
  const { layer } = setup(t);
  layer.setAnnotations([annotation(1)]);
  await layer.whenReady(1);

  layer.setHidden(1, true);
  assert.equal(layer.isHidden(1), true);
  assert.deepEqual(drawn(layer), []);
  assert.equal(layer.annotationAt(10.5, 20.5), null);

  layer.setHidden(1, false);
  assert.equal(drawn(layer).length, 1);
  assert.equal(layer.annotationAt(10.5, 20.5), 1);
});

test("the annotation being drawn again is left to the drawing layer: not drawn, not tapped", async (t) => {
  const { layer } = setup(t);
  layer.setAnnotations([annotation(1)]);
  await layer.whenReady(1);
  layer.setEditing(1);
  assert.deepEqual(drawn(layer), []);
  assert.equal(layer.annotationAt(10.5, 20.5), null);
  layer.setEditing(null);
  assert.equal(drawn(layer).length, 1);
});

test("smaller annotations are drawn last, on top, as the export gives them the pixels", async (t) => {
  const { layer } = setup(t);
  layer.setAnnotations([
    annotation(1, { bbox: [0, 0, 3, 3], area: 8 }),
    annotation(2, { bbox: [5, 0, 8, 3], area: 2 }),
    annotation(3, { bbox: [9, 0, 12, 3], area: 50 }),
    annotation(4, { bbox: [13, 0, 16, 3], area: 8 }),
  ]);
  await Promise.all([1, 2, 3, 4].map((id) => layer.whenReady(id)));
  // biggest first; for the same area the lower number last (it wins the pixel in the export)
  assert.deepEqual(drawn(layer).map((call) => call.x), [9, 13, 0, 5]);
});

// --------------------------------------------------------------------------- tapping

test("a tap on a painted pixel finds the annotation; the hole of a ring finds nothing", async (t) => {
  const { layer } = setup(t);
  layer.setAnnotations([annotation(1)]);
  assert.equal(layer.annotationAt(10.5, 20.5), null, "nothing can be tapped before its mask is in");
  await layer.whenReady(1);
  assert.equal(layer.annotationAt(10.5, 20.5), 1);
  assert.equal(layer.annotationAt(11.5, 21.5), null);
  assert.equal(layer.annotationAt(30, 30), null);
});

test("where annotations overlap, a tap finds the smaller one", async (t) => {
  const { layer } = setup(t, { masks: { 1: ["###", "###", "###"], 2: ["#"] } });
  layer.setAnnotations([annotation(1, { bbox: [0, 0, 3, 3], area: 9 }), annotation(2, { bbox: [1, 1, 2, 2], area: 1 })]);
  await Promise.all([layer.whenReady(1), layer.whenReady(2)]);
  assert.equal(layer.annotationAt(1.5, 1.5), 2);
  assert.equal(layer.annotationAt(0.5, 0.5), 1);
});

// --------------------------------------------------------------------------- telling the viewer

test("the viewer is told to draw again when what is shown changes, and only then", async (t) => {
  const { layer, changes } = setup(t);
  layer.setAnnotations([annotation(1)]);
  const listed = changes();
  await layer.whenReady(1);
  assert.equal(changes(), listed + 1, "the mask came in");

  layer.select(1);
  layer.setHidden(1, true);
  layer.setEditing(1);
  assert.equal(changes(), listed + 4);

  drawn(layer);
  drawn(layer);
  layer.annotationAt(1, 1);
  assert.equal(changes(), listed + 4, "drawing and tapping change nothing");

  layer.select(1);
  layer.setHidden(1, true);
  layer.setEditing(1);
  assert.equal(changes(), listed + 4, "setting what is already set changes nothing");
});

test("after destroy, a mask that arrives late is let go and the viewer is not told", async (t) => {
  const pending = later();
  const { layer, changes } = setup(t, { fetchMask: () => pending.promise });
  layer.setAnnotations([annotation(1)]);
  const before = changes();
  layer.destroy();
  pending.resolve(await serverMask(RING));
  await layer.whenReady(1);
  await settle();
  assert.equal(changes(), before);
  assert.deepEqual(drawn(layer), []);
});
