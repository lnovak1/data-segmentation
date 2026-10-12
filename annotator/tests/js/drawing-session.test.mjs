/**
 * Tests for web/js/drawing-session.js: drawing one annotation on the image screen, from "Draw" to
 * the label picker (the mode machine, the drawing layer, the Pencil's events, autosave and the
 * draft question, undo).
 *
 * The session touches the page only through what it is given, so here it is given stand-ins: a
 * viewer that plays the Pencil's events (`fakeViewer`), a screen that writes down what it is told
 * to show, say and ask and can press a sheet's buttons (`fakeScreen`), drafts kept in a Map
 * (`fakeDrafts`), and fake canvases for the drawing layer (fake-canvas.mjs).
 *
 * What they guard: nothing can be drawn before the image's draft has been looked for and, if there
 * is one, the expert has said what to do with it (a quick "Draw" must not overwrite it); "Finish"
 * closes a lasso that is still being drawn; "Cancel" asks before throwing a drawing away, and not
 * when there is nothing to lose; the Pencil paints only after "Draw"; a draft is saved a second
 * after a change, and at once when the screen is left or the page hidden; a new drawing is handed
 * to onSave only once its draft says that the upload is on its way; a restored draft comes back
 * with its client id. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { DRAFT_WRITE_MS, startDrawingSession } from "../../web/js/drawing-session.js";
import { setLang } from "../../web/js/i18n.js";
import { FakeCanvas, fakeDocument, readBlob } from "./fake-canvas.mjs";
import { setGlobal } from "./helpers.mjs";

/** The picture's size, the image's draft key, and what a v4 UUID looks like. */
const W = 40;
const H = 30;
const KEY = "dev/img_a";
const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

test.before(() => setLang("pt"));      // the sheets are found by their Portuguese texts

// --------------------------------------------------------------------------- the stand-ins

/** A viewer: listeners by event name, `emit` plays an event, and what was asked of it is counted. */
function fakeViewer() {
  const listeners = new Map();
  return {
    frames: 0,
    zoomed: [],
    on(name, callback) {
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name).add(callback);
      return () => listeners.get(name).delete(callback);
    },
    emit(name, payload) {
      for (const callback of [...(listeners.get(name) ?? [])]) callback(payload);
    },
    requestRender() {
      this.frames += 1;
    },
    clientToImage: (clientX, clientY) => ({ x: clientX, y: clientY }),
    zoomToRect(rect) {
      this.zoomed.push(rect);
    },
    listenerCount: () => [...listeners.values()].reduce((sum, set) => sum + set.size, 0),
  };
}

/** The screen: the last state shown, the messages said, the sheets asked; `press` a sheet's button. */
function fakeScreen() {
  const screen = {
    state: null,
    said: [],
    sheets: [],
    show: (state) => {
      screen.state = state;
    },
    say: (text) => screen.said.push(text),
    ask: (sheet) => screen.sheets.push(sheet),
    /** Press the button with this label on the last sheet (a real sheet closes, then acts). */
    press(label) {
      const action = screen.sheets.at(-1).actions.find((candidate) => candidate.label === label);
      assert.ok(action, `the last sheet has no button "${label}"`);
      action.onClick();
    },
  };
  return screen;
}

/** Drafts kept in a Map, with the shape of autosave.js. */
function fakeDrafts(entries = {}) {
  const drafts = {
    store: new Map(Object.entries(entries)),
    cleared: 0,
    get: async (key) => drafts.store.get(key) ?? null,
    save: async (key, draft) => {
      drafts.store.set(key, draft);
      return true;
    },
    clear: async (key) => {
      drafts.cleared += 1;
      drafts.store.delete(key);
      return true;
    },
  };
  return drafts;
}

/** Let the promises that have settled run what waits on them (the timers of the page are not needed). */
const settle = () => new Promise((resolve) => setImmediate(resolve));

/** A promise that the test resolves when it chooses. */
function later() {
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

/**
 * A session on a 40 x 30 picture, with stand-ins; `leave` runs the screen's cleanups. After the
 * test, the screen is left first and the fake document taken away last (the cleanups use it).
 * `saves` lists what was handed to onSave; `time.now` is the page's clock, which the test moves.
 */
function setup(t, { draftLookup = Promise.resolve(null), drafts = fakeDrafts(), displayScale = 1, time = { now: 0 } } = {}) {
  const restoreDocument = fakeDocument(setGlobal);
  const viewer = fakeViewer();
  const screen = fakeScreen();
  const pickers = [];
  const selected = [];
  const saves = [];
  const cleanups = [];
  const controller = new AbortController();
  const drawing = startDrawingSession({
    viewer,
    width: W,
    height: H,
    displayScale,
    draftKey: KEY,
    draftLookup,
    signal: controller.signal,
    onLeave: (cleanup) => cleanups.push(cleanup),
    screen,
    onOpenPicker: (picker) => pickers.push(picker),
    onSelectAt: (x, y) => selected.push({ x, y }),
    onSave: (save) => saves.push(save),
    drafts,
    now: () => time.now,
  });
  const leave = () => {
    if (controller.signal.aborted) return;
    controller.abort();
    for (const cleanup of cleanups.splice(0).reverse()) cleanup();
  };
  t.after(() => {
    leave();
    restoreDocument();
  });
  return { drawing, viewer, screen, drafts, pickers, selected, saves, leave, time };
}

/** A Pencil stroke through these points, as the viewer reports one. */
function pencil(viewer, points) {
  const event = { pressure: 1, buttons: 1 };
  viewer.emit("pen-down", { ...points[0], event });
  for (const point of points.slice(1)) viewer.emit("pen-move", { ...point, event });
  viewer.emit("pen-up", { ...points.at(-1), event });
}

/** What the session draws over the picture (its layer), at scale 1; the guide lines left out. */
function shown(drawing) {
  const target = new FakeCanvas(W, H);
  const context = target.getContext("2d");
  context.stroke = () => {};
  context.fill = () => {};
  drawing.render(context, { scale: 1, tx: 0, ty: 0 });
  return target;
}

/** How many pixels of a fake canvas are not transparent. */
function countDrawn(canvas) {
  let count = 0;
  for (let i = 3; i < canvas.pixels.length; i += 4) if (canvas.pixels[i] > 0) count += 1;
  return count;
}

/** A mask as the server sends it, decoded: white (drawn) and black, every pixel opaque. */
function serverBitmap(rows) {
  const bitmap = new FakeCanvas(rows[0].length, rows.length);
  rows.forEach((line, y) => {
    [...line].forEach((char, x) => {
      bitmap.pixels.set(char === "#" ? [255, 255, 255, 255] : [0, 0, 0, 255], (y * bitmap.width + x) * 4);
    });
  });
  return bitmap;
}

/** The page is hidden (another app, the iPad asleep) or shown again. */
function setVisibility(state) {
  globalThis.document.visibilityState = state;
  globalThis.document.fire("visibilitychange");
}

/**
 * Draw, finish and choose a label, and let the draft be written: the session is saving, and
 * `saves.at(-1)` is the save. (A new drawing is handed to onSave once its draft is written.)
 */
async function drawAndChoose({ drawing, viewer, pickers }, labelId = 7, unsure = false) {
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  drawing.finish();
  pickers.at(-1).choose(labelId, unsure);
  await settle();
}

/** A session that is ready, in drawing mode. */
async function drawingNow(t, options) {
  const parts = setup(t, options);
  await settle();
  parts.drawing.draw();
  return parts;
}

// --------------------------------------------------------------------------- the draft comes first

test("drawing can begin only once the draft check has answered", async (t) => {
  const lookup = later();
  const { drawing, screen } = setup(t, { draftLookup: lookup.promise });
  assert.equal(screen.state.ready, false);
  drawing.draw();
  assert.equal(screen.state.mode, "idle", "Draw does nothing while the answer is awaited");

  lookup.resolve(null);
  await settle();
  assert.equal(screen.state.ready, true);
  drawing.draw();
  assert.equal(screen.state.mode, "drawing");
});

test("a draft found as the screen opens is offered first; Descartar throws it away, then drawing may begin", async (t) => {
  const draft = { annotationId: null, clientUuid: null, offsetX: 0, offsetY: 0, png: new Blob([]), savedAt: "2026-10-12T10:00:00.000Z" };
  const drafts = fakeDrafts({ [KEY]: draft });
  const { drawing, screen } = setup(t, { draftLookup: drafts.get(KEY), drafts });
  await settle();

  assert.equal(screen.sheets.length, 1);
  assert.equal(screen.sheets[0].title, "Restaurar desenho não concluído?");
  assert.equal(screen.state.ready, false, "nothing may be drawn before the question is answered");
  drawing.draw();
  assert.equal(screen.state.mode, "idle");

  screen.press("Descartar");
  await settle();
  assert.equal(drafts.store.has(KEY), false);
  assert.equal(screen.state.ready, true);
});

test("Restaurar puts the draft's drawing back, in drawing mode, zoomed to it, with its client id", async (t) => {
  t.after(setGlobal("createImageBitmap", async (blob) => {
    const picture = await readBlob(blob);
    const bitmap = new FakeCanvas(picture.width, picture.height);
    bitmap.pixels.set(picture.pixels);
    return bitmap;
  }));
  const crop = new FakeCanvas(4, 2);
  crop.pixels.fill(255);      // white, opaque: drawn
  const png = await new Promise((resolve) => crop.toBlob(resolve, "image/png"));
  const draft = { annotationId: null, clientUuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d", offsetX: 10, offsetY: 12, png, savedAt: "2026-10-12T10:00:00.000Z" };
  const drafts = fakeDrafts({ [KEY]: draft });
  const { drawing, screen, viewer, leave } = setup(t, { draftLookup: drafts.get(KEY), drafts });
  await settle();

  screen.press("Restaurar");
  await settle();
  assert.equal(screen.state.mode, "drawing");
  assert.equal(screen.state.ready, true);
  const picture = shown(drawing);
  assert.equal(picture.alphaAt(10, 12), 255);
  assert.equal(picture.alphaAt(13, 13), 255);
  assert.equal(countDrawn(picture), 8);
  assert.deepEqual(viewer.zoomed.at(-1), { x0: 10, y0: 12, x1: 14, y1: 14 });

  // The next draft of this drawing still carries the id it was given at Draw.
  pencil(viewer, [{ x: 30, y: 20 }, { x: 35, y: 20 }]);
  leave();
  await settle();
  assert.equal(drafts.store.get(KEY).clientUuid, draft.clientUuid);
});

test("a draft check that never answers lets drawing begin after 3 seconds", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  t.mock.method(console, "warn", () => {});
  const { drawing, screen } = setup(t, { draftLookup: new Promise(() => {}) });
  t.mock.timers.tick(2999);
  await settle();
  assert.equal(screen.state.ready, false);
  t.mock.timers.tick(1);
  await settle();
  assert.equal(screen.state.ready, true);
  drawing.draw();
  assert.equal(screen.state.mode, "drawing");
});

// --------------------------------------------------------------------------- the buttons

test("Finish while a lasso is still being drawn closes it first, and the label picker opens", async (t) => {
  const { drawing, viewer, screen, pickers } = await drawingNow(t);
  drawing.chooseTool("lasso");
  const event = { pressure: 1, buttons: 1 };
  viewer.emit("pen-down", { x: 5, y: 5, event });
  for (const point of [{ x: 25, y: 5 }, { x: 25, y: 20 }, { x: 5, y: 20 }]) viewer.emit("pen-move", { ...point, event });

  drawing.finish();      // the Pencil has not been lifted
  assert.equal(screen.state.mode, "labeling");
  assert.equal(pickers.length, 1);
  assert.deepEqual(screen.said, [], "no warning that nothing is drawn");
  assert.equal(countDrawn(shown(drawing)), 20 * 15, "the lasso was filled");
});

test("Finish with nothing drawn says so and stays in drawing", async (t) => {
  const { drawing, screen, pickers } = await drawingNow(t);
  drawing.finish();
  assert.equal(screen.state.mode, "drawing");
  assert.deepEqual(screen.said, ["Nada foi desenhado. Desenhe a lesão antes de concluir."]);
  assert.equal(pickers.length, 0);
});

test("the picker's way back returns to the drawing", async (t) => {
  const { drawing, viewer, screen, pickers } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  drawing.finish();
  pickers[0].cancel();
  assert.equal(screen.state.mode, "drawing");
  assert.ok(shown(drawing).alphaAt(15, 10) > 0);
});

test("Cancel with something drawn asks first: Continuar desenhando keeps it, Descartar throws it away", async (t) => {
  const { drawing, viewer, screen, drafts } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);

  drawing.cancel();
  assert.equal(screen.sheets.at(-1).title, "Descartar este desenho?");
  assert.equal(screen.state.mode, "drawing", "nothing is thrown away before the answer");
  screen.press("Continuar desenhando");
  assert.equal(screen.state.mode, "drawing");
  assert.ok(shown(drawing).alphaAt(15, 10) > 0);

  drawing.cancel();
  screen.press("Descartar");
  assert.equal(screen.state.mode, "idle");
  assert.equal(countDrawn(shown(drawing)), 0);
  assert.equal(drafts.cleared, 1, "and its draft");
});

test("Cancel with nothing drawn cancels at once, without asking", async (t) => {
  const { drawing, screen } = await drawingNow(t);
  drawing.cancel();
  assert.equal(screen.sheets.length, 0);
  assert.equal(screen.state.mode, "idle");
});

test("undo and redo, from the buttons and from a two-finger tap", async (t) => {
  const { drawing, viewer, screen } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  assert.equal(screen.state.canUndo, true);

  viewer.emit("undo");
  assert.equal(countDrawn(shown(drawing)), 0);
  assert.equal(screen.state.canRedo, true);
  drawing.redo();
  assert.ok(shown(drawing).alphaAt(15, 10) > 0);
  drawing.undo();
  assert.equal(countDrawn(shown(drawing)), 0);
});

// --------------------------------------------------------------------------- the Pencil

test("the Pencil paints only after Draw, and its taps before are handed to onSelectAt", async (t) => {
  const { drawing, viewer, selected } = setup(t);
  await settle();
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  assert.equal(countDrawn(shown(drawing)), 0, "idle: nothing painted");
  viewer.emit("pen-tap", { x: 7, y: 8, event: {} });
  assert.deepEqual(selected, [{ x: 7, y: 8 }]);

  drawing.draw();
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  assert.ok(shown(drawing).alphaAt(15, 10) > 0);
});

// --------------------------------------------------------------------------- autosave

test("a draft is saved a second after the last change, not before", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { viewer, drafts } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);

  t.mock.timers.tick(999);
  await settle();
  assert.equal(drafts.store.has(KEY), false);
  t.mock.timers.tick(1);
  await settle();
  const saved = drafts.store.get(KEY);
  assert.equal(saved.annotationId, null);
  assert.match(saved.clientUuid, UUID_V4);
  assert.ok(saved.png instanceof Blob);
  assert.ok(Number.isInteger(saved.offsetX) && Number.isInteger(saved.offsetY));
  assert.ok(!Number.isNaN(Date.parse(saved.savedAt)));
});

test("leaving the screen saves a pending draft at once, and stops listening to the Pencil", async (t) => {
  const { viewer, drafts, leave } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  leave();
  await settle();
  assert.ok(drafts.store.has(KEY));
  assert.equal(viewer.listenerCount(), 0);
  assert.equal(globalThis.document.listenerCount(), 0);
});

test("hiding the page saves a pending draft at once", async (t) => {
  const { viewer, drafts } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  globalThis.document.visibilityState = "hidden";
  globalThis.document.fire("visibilitychange");
  await settle();
  assert.ok(drafts.store.has(KEY));
});

// --------------------------------------------------------------------------- saving (the label was chosen)

test("a chosen label hands the drawing to onSave with its id, strokes and seconds; Draw waits for the answer", async (t) => {
  const parts = await drawingNow(t);
  const { drawing, viewer, screen, pickers, saves, time } = parts;
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  time.now = 5000;
  pencil(viewer, [{ x: 5, y: 20 }, { x: 30, y: 20 }]);
  time.now = 7000;
  drawing.finish();
  time.now = 10_000;                 // the time spent choosing the label counts too
  pickers[0].choose(7, true);
  await settle();                    // (its draft is written first)

  assert.equal(saves.length, 1);
  const [save] = saves;
  assert.equal(save.annotationId, null);
  assert.equal(save.labelId, 7);
  assert.equal(save.unsure, true);
  assert.match(save.clientUuid, UUID_V4);
  assert.equal(save.strokeCount, 2);
  assert.equal(save.activeSeconds, 10);
  assert.equal(screen.state.mode, "idle");
  assert.equal(screen.state.saving, true);
  assert.equal(screen.state.ready, false, "Draw is unusable while the save is on its way");
  drawing.draw();
  assert.equal(screen.state.mode, "idle");

  const crop = await save.exportCrop();
  assert.ok(crop.blob instanceof Blob, "the drawing is still there to be sent");
});

test("saved() ends the drawing: the layer is cleared, the draft thrown away, and Draw usable again", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const parts = await drawingNow(t);
  const { drawing, viewer, screen, drafts, saves } = parts;
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  t.mock.timers.tick(1000);
  await settle();
  assert.ok(drafts.store.has(KEY), "a draft was kept while drawing");
  drawing.finish();
  parts.pickers[0].choose(7, false);
  await settle();

  saves[0].saved();
  await settle();
  assert.equal(screen.state.saving, false);
  assert.equal(screen.state.ready, true);
  assert.equal(countDrawn(shown(drawing)), 0);
  assert.equal(drafts.store.has(KEY), false);
});

test("failed() goes back to drawing the same annotation, the drawing as it was and its draft kept", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const parts = await drawingNow(t);
  const { drawing, screen, drafts, saves, pickers } = parts;
  await drawAndChoose(parts);
  t.mock.timers.tick(1000);
  await settle();

  saves[0].failed();
  await settle();
  assert.equal(screen.state.mode, "drawing");
  assert.equal(screen.state.saving, false);
  assert.ok(shown(drawing).alphaAt(15, 10) > 0, "the drawing is intact");
  assert.ok(drafts.store.has(KEY), "and its draft is kept");

  // Saved again, it is the same drawing: the same client id, so the server cannot make it twice.
  // The server refused the first upload, so nothing of it was kept and there is nothing to bring
  // up to date: the new label goes with a plain create.
  drawing.finish();
  pickers.at(-1).choose(8, false);
  await settle();
  assert.equal(saves.length, 2);
  assert.equal(saves[1].clientUuid, saves[0].clientUuid);
  assert.equal(saves[1].labelId, 8);
  assert.equal(saves[1].uncertain, null);
});

test("after a failure that may have been kept, the next save keeps the client id and says what changed since", async (t) => {
  // The server answers a repeated client id with the annotation it kept, whatever the repeat
  // carries (retry.js): so the next save must say that an earlier one may have been kept, whether
  // the drawing changed since, and the effort since, for the screen to bring the kept one up to date.
  const parts = await drawingNow(t);
  const { drawing, viewer, saves, pickers, time } = parts;
  await drawAndChoose(parts, 7);                       // one stroke, label 7, at 0 s: may have been kept
  saves[0].failed({ maybeKept: true });
  time.now = 10_000;
  drawing.finish();
  pickers.at(-1).choose(8, false);                     // another label, the same drawing
  await settle();
  assert.equal(saves[1].clientUuid, saves[0].clientUuid, "never a new id: that would make a duplicate");
  assert.equal(saves[1].labelId, 8);
  assert.deepEqual(saves[1].uncertain, { drawingChanged: false, activeSeconds: 10, strokeCount: 0 });

  saves[1].failed({ maybeKept: true });
  pencil(viewer, [{ x: 5, y: 20 }, { x: 30, y: 20 }]);  // a correction of the drawing
  time.now = 15_000;
  drawing.finish();
  pickers.at(-1).choose(8, false);
  await settle();
  assert.deepEqual(saves[2].uncertain, { drawingChanged: true, activeSeconds: 15, strokeCount: 1 },
    "the effort counts from the first save that may have been kept");
});

test("a refusal after an uncertain failure does not make the uncertain one go away", async (t) => {
  const parts = await drawingNow(t);
  const { drawing, saves, pickers } = parts;
  await drawAndChoose(parts);
  saves[0].failed({ maybeKept: true });
  drawing.finish();
  pickers.at(-1).choose(7, false);
  await settle();
  saves[1].failed();                                   // refused: this one was not kept, the first one may be
  drawing.finish();
  pickers.at(-1).choose(7, false);
  await settle();
  assert.deepEqual(saves[2].uncertain, { drawingChanged: false, activeSeconds: 0, strokeCount: 0 });
});

test("an answer counts only for its own attempt: a late answer of an earlier save changes nothing", async (t) => {
  const parts = await drawingNow(t);
  const { drawing, screen, drafts, saves, pickers } = parts;
  await drawAndChoose(parts);
  saves[0].failed({ maybeKept: true });
  drawing.finish();
  pickers.at(-1).choose(7, false);                     // the second attempt is on its way
  await settle();

  saves[0].saved();                                    // a late "saved" of the first attempt
  await settle();
  assert.equal(screen.state.saving, true, "the second attempt is still on its way");
  assert.ok(shown(drawing).alphaAt(15, 10) > 0, "the drawing was not thrown away");
  assert.ok(drafts.store.has(KEY), "nor its draft");

  saves[1].failed();                                   // the second attempt's own answer is heard
  assert.equal(screen.state.mode, "drawing");
  assert.equal(screen.state.saving, false);
});

test("while a new drawing is uploaded its draft says so, and a refusal takes that back", async (t) => {
  // So that a reload, or leaving the screen during the upload, still knows the upload may have
  // been kept (see the restore test below).
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const parts = await drawingNow(t);
  const { drafts, saves, time } = parts;
  time.now = 4000;
  await drawAndChoose(parts);
  await settle();
  assert.deepEqual(drafts.store.get(KEY).uncertain, [{ revision: 1, seconds: 4, strokes: 1 }]);

  saves[0].failed();                                   // refused: it was not kept after all
  t.mock.timers.tick(1000);
  await settle();
  assert.deepEqual(drafts.store.get(KEY).uncertain, []);
});

/** Drafts whose writing waits until the test lets it finish (`written.resolve()`). */
function slowDrafts() {
  const drafts = fakeDrafts();
  const written = later();
  const save = drafts.save;
  drafts.save = async (key, draft) => {
    await written.promise;
    return save(key, draft);
  };
  return { drafts, written };
}

test("a new drawing is sent only once its draft says that the upload is on its way", async (t) => {
  // Should the page die after the upload leaves but before the draft says so, a restored drawing,
  // corrected and saved again, would get the server's first copy back and the correction would
  // be lost without a word (retry.js). So the draft is written first, and then the upload leaves.
  const { drafts, written } = slowDrafts();
  const parts = await drawingNow(t, { drafts });
  await drawAndChoose(parts);
  assert.equal(parts.saves.length, 0, "not while the draft is being written");
  assert.equal(parts.screen.state.saving, true, "though the save has begun: Draw waits");

  written.resolve();
  await settle();
  assert.equal(parts.saves.length, 1);
  assert.deepEqual(drafts.store.get(KEY).uncertain, [{ revision: 1, seconds: 0, strokes: 1 }]);
});

test("a draft that is never written does not hold the drawing back for good: it is sent after 3 seconds", async (t) => {
  // A broken IndexedDB may never answer (the draft check has the same limit): the expert must still
  // be able to save, as before the draft was waited for.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const warn = t.mock.method(console, "warn", () => {});
  const { drafts } = slowDrafts();                     // `written` is never resolved
  const parts = await drawingNow(t, { drafts });
  await drawAndChoose(parts);
  t.mock.timers.tick(DRAFT_WRITE_MS - 1);
  await settle();
  assert.equal(parts.saves.length, 0, "it is waited for, up to the limit");

  t.mock.timers.tick(1);
  await settle();
  assert.equal(parts.saves.length, 1);
  assert.equal(warn.mock.callCount(), 1, "and the console says why");
});

test("a drawing whose screen is left while its draft is written is not sent; the draft keeps it", async (t) => {
  const { drafts, written } = slowDrafts();
  const parts = await drawingNow(t, { drafts });
  await drawAndChoose(parts);

  parts.leave();
  written.resolve();
  await settle();
  assert.equal(parts.saves.length, 0);
  assert.ok(drafts.store.has(KEY), "the drawing is in its draft, to be restored");
});

test("a drawing restored from the draft of an upload that may have been kept is brought up to date the same way", async (t) => {
  t.after(setGlobal("createImageBitmap", async (blob) => {
    const picture = await readBlob(blob);
    const bitmap = new FakeCanvas(picture.width, picture.height);
    bitmap.pixels.set(picture.pixels);
    return bitmap;
  }));
  const crop = new FakeCanvas(4, 2);
  crop.pixels.fill(255);
  const png = await new Promise((resolve) => crop.toBlob(resolve, "image/png"));
  const draft = {
    annotationId: null, clientUuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d", offsetX: 10, offsetY: 12, png,
    savedAt: "2026-10-12T10:00:00.000Z", activeSeconds: 8, strokeCount: 2,
    revision: 2, uncertain: [{ revision: 2, seconds: 8, strokes: 2 }],      // taken while it was uploaded
  };
  const drafts = fakeDrafts({ [KEY]: draft });
  const time = { now: 500_000 };
  const parts = setup(t, { draftLookup: drafts.get(KEY), drafts, time });
  await settle();
  parts.screen.press("Restaurar");
  await settle();

  time.now += 2000;
  parts.drawing.finish();                              // saved again as it was
  parts.pickers.at(-1).choose(7, false);
  await settle();
  assert.equal(parts.saves[0].clientUuid, draft.clientUuid);
  assert.deepEqual(parts.saves[0].uncertain, { drawingChanged: false, activeSeconds: 2, strokeCount: 0 });

  parts.saves[0].failed();
  pencil(parts.viewer, [{ x: 30, y: 20 }, { x: 35, y: 20 }]);   // corrected after the restore
  parts.drawing.finish();
  parts.pickers.at(-1).choose(7, false);
  await settle();
  assert.equal(parts.saves[1].uncertain.drawingChanged, true);
});

test("a drawing of a saved annotation carries no such uncertainty: its saves are versions, not creates", async (t) => {
  const parts = setup(t);
  await settle();
  const { drawing, saves, pickers } = parts;
  drawing.edit({ annotation_id: 4, bbox: [10, 10, 13, 13] }, serverBitmap(["###", "###", "###"]));
  drawing.finish();
  pickers.at(-1).choose(3, false);
  saves[0].failed({ maybeKept: true });
  drawing.finish();
  pickers.at(-1).choose(3, false);
  assert.equal(saves[1].uncertain, null);
});

test("an answer that comes for a drawing that is over changes nothing", async (t) => {
  const parts = await drawingNow(t);
  const { drawing, viewer, screen, saves } = parts;
  await drawAndChoose(parts);
  const first = saves[0];
  first.saved();

  drawing.draw();                                      // a second drawing, now being saved
  await drawAndChoose(parts, 9);
  assert.equal(screen.state.saving, true);

  first.failed();                                      // late (or twice) for the first drawing
  first.saved();
  assert.equal(screen.state.mode, "idle", "not sent back to drawing by someone else's failure");
  assert.equal(screen.state.saving, true, "the second save is still on its way");
  assert.ok(shown(drawing).alphaAt(15, 10) > 0, "the second drawing was not thrown away");

  saves[1].saved();
  saves[1].saved();                                    // a second call of its own: nothing more happens
  assert.equal(screen.state.saving, false);
  viewer.emit("pen-tap", { x: 1, y: 1, event: {} });  // and the session is as good as new
  assert.equal(screen.state.mode, "idle");
});

test("a label chosen in the picker of a drawing that is over is ignored", async (t) => {
  const parts = await drawingNow(t);
  const { drawing, viewer, screen, pickers, saves } = parts;
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  drawing.finish();
  const old = pickers[0];
  old.cancel();                                        // back to the drawing...
  drawing.cancel();
  screen.press("Descartar");                           // ...which is thrown away
  drawing.draw();
  pencil(viewer, [{ x: 5, y: 20 }, { x: 30, y: 20 }]);
  drawing.finish();                                    // a new picker, for a new drawing

  old.choose(3, false);
  assert.equal(saves.length, 0);
  assert.equal(screen.state.mode, "labeling");
});

test("the seconds of an annotation leave out the time the page was hidden", async (t) => {
  const parts = await drawingNow(t);
  const { time, saves } = parts;
  time.now = 4000;
  setVisibility("hidden");
  time.now = 64_000;                                   // a minute with the iPad locked
  setVisibility("visible");
  time.now = 67_000;
  await drawAndChoose(parts);
  assert.equal(saves[0].activeSeconds, 7);
});

// --------------------------------------------------------------------------- drawing a saved annotation again

test("edit() puts the saved mask on the layer at display size, and the save is for that annotation", async (t) => {
  const parts = setup(t, { displayScale: 0.5 });
  await settle();
  const { drawing, screen, pickers, saves } = parts;
  // 4 x 4 pixels of the original at (20, 10): at display_scale 0.5, 2 x 2 at (10, 5)
  const mask = serverBitmap(["####", "####", "####", "####"]);
  assert.equal(drawing.edit({ annotation_id: 12, bbox: [20, 10, 24, 14] }, mask), true);
  assert.equal(screen.state.mode, "drawing");
  assert.equal(screen.state.annotationId, 12);
  const picture = shown(drawing);
  assert.equal(countDrawn(picture), 4);
  assert.ok(picture.alphaAt(10, 5) > 0 && picture.alphaAt(11, 6) > 0);
  assert.equal(screen.state.canUndo, false, "the mask is where the drawing starts, not a change to undo");

  drawing.finish();
  assert.equal(pickers[0].annotationId, 12);
  pickers[0].choose(3, false);
  assert.equal(saves[0].annotationId, 12);
  assert.equal(saves[0].clientUuid, null, "an edit is told apart by its number, not by a client id");
});

test("edit() reads a server mask: black is not drawn", async (t) => {
  const parts = setup(t);
  await settle();
  const ring = serverBitmap(["###", "#.#", "###"]);
  parts.drawing.edit({ annotation_id: 4, bbox: [10, 10, 13, 13] }, ring);
  const picture = shown(parts.drawing);
  assert.equal(countDrawn(picture), 8);
  assert.equal(picture.alphaAt(11, 11), 0);
});

test("edit() is refused before the draft check, while drawing, and while a save is on its way", async (t) => {
  const lookup = later();
  const parts = setup(t, { draftLookup: lookup.promise });
  const { drawing, screen } = parts;
  const annotation = { annotation_id: 4, bbox: [10, 10, 13, 13] };
  const mask = serverBitmap(["###", "###", "###"]);
  assert.equal(drawing.edit(annotation, mask), false, "before the draft check");
  assert.equal(screen.state.mode, "idle");

  lookup.resolve(null);
  await settle();
  drawing.draw();
  assert.equal(drawing.edit(annotation, mask), false, "while drawing");
  await drawAndChoose(parts);
  assert.equal(drawing.edit(annotation, mask), false, "while saving");
  assert.equal(screen.state.mode, "idle");
});

// --------------------------------------------------------------------------- the draft keeps the time

test("a draft keeps the seconds and the strokes the drawing took so far", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { viewer, drafts, time } = await drawingNow(t);
  pencil(viewer, [{ x: 5, y: 10 }, { x: 30, y: 10 }]);
  pencil(viewer, [{ x: 5, y: 20 }, { x: 30, y: 20 }]);
  time.now = 8000;
  t.mock.timers.tick(1000);
  await settle();
  const draft = drafts.store.get(KEY);
  assert.equal(draft.activeSeconds, 8);
  assert.equal(draft.strokeCount, 2);
});

test("a restored drawing goes on from the seconds and strokes its draft kept", async (t) => {
  t.after(setGlobal("createImageBitmap", async (blob) => {
    const picture = await readBlob(blob);
    const bitmap = new FakeCanvas(picture.width, picture.height);
    bitmap.pixels.set(picture.pixels);
    return bitmap;
  }));
  const crop = new FakeCanvas(4, 2);
  crop.pixels.fill(255);
  const png = await new Promise((resolve) => crop.toBlob(resolve, "image/png"));
  const draft = { annotationId: null, clientUuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d", offsetX: 10, offsetY: 12, png,
    savedAt: "2026-10-12T10:00:00.000Z", activeSeconds: 8, strokeCount: 2 };
  const drafts = fakeDrafts({ [KEY]: draft });
  const time = { now: 500_000 };                       // a new page: its clock starts anywhere
  const parts = setup(t, { draftLookup: drafts.get(KEY), drafts, time });
  await settle();
  parts.screen.press("Restaurar");
  await settle();
  time.now += 2000;
  await drawAndChoose(parts);
  assert.equal(parts.saves[0].activeSeconds, 10);
  assert.equal(parts.saves[0].strokeCount, 3);
  assert.equal(parts.saves[0].clientUuid, draft.clientUuid);
});

test("a draft from before the effort was kept starts counting from nothing", async (t) => {
  t.after(setGlobal("createImageBitmap", async () => new FakeCanvas(2, 2)));
  const draft = { annotationId: null, clientUuid: null, offsetX: 0, offsetY: 0, png: new Blob([]),
    savedAt: "2026-10-12T10:00:00.000Z" };
  const drafts = fakeDrafts({ [KEY]: draft });
  const parts = setup(t, { draftLookup: drafts.get(KEY), drafts });
  await settle();
  parts.screen.press("Restaurar");
  await settle();
  parts.time.now = 3000;
  await drawAndChoose(parts);
  assert.equal(parts.saves[0].activeSeconds, 3);
  assert.equal(parts.saves[0].strokeCount, 1);
});
