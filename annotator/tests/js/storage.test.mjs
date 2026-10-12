/**
 * Tests for web/js/storage.js: localStorage that never throws.
 *
 * Safari can refuse a page its localStorage, and Node (where these tests run) has none. Either way
 * the page must carry on: nothing is remembered, and nothing breaks. Run them with
 * `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import {
  NAME_KEY,
  adjustmentsKey,
  load,
  loadAdjustments,
  rememberedName,
  save,
  saveAdjustments,
} from "../../web/js/storage.js";
import { NO_ADJUSTMENTS } from "../../web/js/lut.js";
import { fakeStorage, setGlobal } from "./helpers.mjs";

test("a saved value is stored in localStorage and read back from it", (context) => {
  const storage = fakeStorage();
  context.after(setGlobal("localStorage", storage));

  assert.equal(save("storage-test/a", "one"), true);

  assert.equal(storage.data.get("storage-test/a"), "one");
  assert.equal(load("storage-test/a"), "one");
});

test("a value that was never saved is null", (context) => {
  context.after(setGlobal("localStorage", fakeStorage()));
  assert.equal(load("storage-test/never"), null);
});

test("values are stored as text", (context) => {
  const storage = fakeStorage();
  context.after(setGlobal("localStorage", storage));

  save("storage-test/number", 42);

  assert.equal(storage.data.get("storage-test/number"), "42");
});

test("with no localStorage (as in Node) nothing is remembered and nothing throws", () => {
  assert.equal(typeof globalThis.localStorage, "undefined");
  assert.equal(save("storage-test/none", "lost"), false);
  assert.equal(load("storage-test/none"), null);
});

test("a localStorage that the browser refuses to give does not stop the page", (context) => {
  // Safari throws when the property itself is read, if all cookies and site data are blocked.
  context.after(setGlobal("localStorage", undefined));        // (its restore removes the getter too)
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    get() {
      throw new DOMException("The operation is insecure.", "SecurityError");
    },
  });

  assert.equal(save("storage-test/blocked", "lost"), false);
  assert.equal(load("storage-test/blocked"), null);
});

test("a localStorage that is full does not stop the page", (context) => {
  const full = {
    getItem: () => null,
    setItem: () => {
      throw new DOMException("The quota has been exceeded.", "QuotaExceededError");
    },
  };
  context.after(setGlobal("localStorage", full));

  assert.equal(save("storage-test/full", "lost"), false);
  assert.equal(load("storage-test/full"), null);
});

test("the annotator's name is remembered under annotator-name", (context) => {
  context.after(setGlobal("localStorage", fakeStorage({ "annotator-name": "Pai" })));

  assert.equal(NAME_KEY, "annotator-name");
  assert.equal(rememberedName(), "Pai");
});

test("no remembered name is an empty text, ready to put in a field", (context) => {
  context.after(setGlobal("localStorage", fakeStorage()));
  assert.equal(rememberedName(), "");
});

// --------------------------------------------------------------------------- the image adjustments

test("the adjustments are kept under adj/<annotator>/<project>", () => {
  assert.equal(adjustmentsKey("Pai", "dev"), "adj/Pai/dev");
});

test("saved adjustments are read back, from the key of that annotator and that project", (context) => {
  const storage = fakeStorage();
  context.after(setGlobal("localStorage", storage));
  const mine = { brightness: 0.1, contrast: 2, gamma: 1.5, invert: true };

  assert.equal(saveAdjustments("Pai", "dev", mine), true);

  assert.deepEqual(JSON.parse(storage.data.get("adj/Pai/dev")), mine);
  assert.deepEqual(loadAdjustments("Pai", "dev"), mine);
});

test("adjustments are per annotator and per project", (context) => {
  context.after(setGlobal("localStorage", fakeStorage()));
  saveAdjustments("Pai", "dev", { ...NO_ADJUSTMENTS, contrast: 2 });

  assert.equal(loadAdjustments("Pai", "dev").contrast, 2);
  assert.equal(loadAdjustments("Pai", "other").contrast, 1, "another project");
  assert.equal(loadAdjustments("Filho", "dev").contrast, 1, "another annotator");
});

test("with nothing saved, the adjustments change nothing", (context) => {
  context.after(setGlobal("localStorage", fakeStorage()));
  assert.deepEqual(loadAdjustments("Pai", "dev"), NO_ADJUSTMENTS);
});

test("damaged text in storage gives the defaults, not an error", (context) => {
  context.after(setGlobal("localStorage", fakeStorage({ "adj/Pai/dev": "{not json" })));
  assert.deepEqual(loadAdjustments("Pai", "dev"), NO_ADJUSTMENTS);
});

test("saved settings out of range are held to the range", (context) => {
  context.after(setGlobal("localStorage", fakeStorage({
    "adj/Pai/dev": JSON.stringify({ brightness: 5, contrast: 0, gamma: "high", invert: true }),
  })));
  assert.deepEqual(loadAdjustments("Pai", "dev"),
    { brightness: 0.5, contrast: 0.5, gamma: 1, invert: true });
});

test("with no localStorage the adjustments are not kept, and nothing breaks", () => {
  assert.equal(saveAdjustments("Pai", "dev", { ...NO_ADJUSTMENTS, gamma: 2 }), false);
  assert.deepEqual(loadAdjustments("Pai", "dev"), NO_ADJUSTMENTS);
});
