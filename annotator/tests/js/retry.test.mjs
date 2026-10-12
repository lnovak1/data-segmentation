/**
 * Tests for web/js/retry.js: saving a new annotation again after an answer that never came.
 *
 * The server keeps the first upload of a drawing it receives (its client id makes uploads of the
 * same drawing one annotation) and answers every later one with that annotation as it is, whatever
 * the later one carried. So when an upload may have been kept without the iPad hearing so (no
 * answer, an abort, a server error), and the expert then changes the drawing, the label or the
 * "unsure" flag and saves again, the answer can be the *old* annotation. What these tests guard:
 * which failures count as "may have been kept"; that the kept annotation is brought up to date
 * with a PUT exactly when it differs from what this save carries (and never otherwise); and that
 * the PUT is based on the version the server returned. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { ApiError } from "../../web/js/api.js";
import { followUpNeeded, mayHaveBeenKept, saveNew } from "../../web/js/retry.js";

// --------------------------------------------------------------------------- which failures are uncertain

test("a save with no answer, an aborted one or a server error may have been kept", () => {
  assert.equal(mayHaveBeenKept(new ApiError(0, { error: "network", message: "Load failed" })), true);
  assert.equal(mayHaveBeenKept(new DOMException("The operation was aborted.", "AbortError")), true);
  assert.equal(mayHaveBeenKept(new ApiError(500, { error: "internal_error", message: "" })), true);
  assert.equal(mayHaveBeenKept(new ApiError(502, { error: "http_error", message: "Bad Gateway" })), true);
});

test("a save the server refused was not kept, nor one that never left the iPad", () => {
  for (const status of [401, 404, 409, 413, 422]) {
    assert.equal(mayHaveBeenKept(new ApiError(status, { error: "x", message: "" })), false, String(status));
  }
  assert.equal(mayHaveBeenKept(new Error("the drawing could not be made into a PNG")), false);
  assert.equal(mayHaveBeenKept(undefined), false);
});

// --------------------------------------------------------------------------- whether to follow up

const KEPT = { annotation_id: 9, version: 1, label_id: 7, unsure: false };

test("the same content needs no follow-up", () => {
  assert.equal(followUpNeeded(KEPT, { labelId: 7, unsure: false, drawingChanged: false }), false);
});

test("a different label, a different unsure flag or a changed drawing each need one", () => {
  assert.equal(followUpNeeded(KEPT, { labelId: 8, unsure: false, drawingChanged: false }), true, "label");
  assert.equal(followUpNeeded(KEPT, { labelId: 7, unsure: true, drawingChanged: false }), true, "unsure");
  assert.equal(followUpNeeded(KEPT, { labelId: 7, unsure: false, drawingChanged: true }), true, "drawing");
});

// --------------------------------------------------------------------------- saving a new annotation

/** A stand-in for image-api.js: writes down the requests, answers what the test says. */
function fakeServer({ created = KEPT, redrawn = { ...KEPT, version: 2 }, redrawFails = null } = {}) {
  const calls = [];
  return {
    calls,
    create: async (sent) => {
      calls.push(["create", sent]);
      return created;
    },
    redraw: async (annotation, sent) => {
      calls.push(["redraw", annotation, sent]);
      if (redrawFails) throw redrawFails;
      return redrawn;
    },
  };
}

const CROP = { blob: new Blob(["png"]), offsetX: 3, offsetY: 4 };
const SENT = { crop: CROP, clientUuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d", labelId: 7, unsure: false, activeSeconds: 30, strokeCount: 5 };

test("a first save is a create, and nothing more", async () => {
  const server = fakeServer();
  assert.equal(await saveNew(server, SENT, null), KEPT);
  assert.deepEqual(server.calls, [["create", SENT]]);
});

test("after an uncertain failure, a kept annotation that matches this save is left as it is", async () => {
  const server = fakeServer();
  const uncertain = { drawingChanged: false, activeSeconds: 12, strokeCount: 1 };
  assert.equal(await saveNew(server, SENT, uncertain), KEPT);
  assert.deepEqual(server.calls.map(([name]) => name), ["create"]);
});

test("after an uncertain failure, a kept annotation that differs is brought up to date on its version", async () => {
  const redrawn = { ...KEPT, version: 2, label_id: 8 };
  const server = fakeServer({ redrawn });
  const corrected = { ...SENT, labelId: 8 };
  const uncertain = { drawingChanged: false, activeSeconds: 12, strokeCount: 1 };

  assert.equal(await saveNew(server, corrected, uncertain), redrawn, "the answer is the brought-up-to-date one");
  const [[, sentFirst], [, based, sentThen]] = server.calls;
  assert.equal(sentFirst, corrected);
  assert.equal(based, KEPT, "based on the annotation the server returned (its version)");
  assert.equal(sentThen.crop, CROP, "with the drawing of this save...");
  assert.equal(sentThen.labelId, 8, "...its label...");
  assert.equal(sentThen.unsure, false, "...and its flag");
  assert.equal(sentThen.activeSeconds, 12, "and only the effort since the save that may have been kept");
  assert.equal(sentThen.strokeCount, 1);
});

test("a changed drawing is brought up to date even when the label and the flag are the same", async () => {
  const server = fakeServer();
  await saveNew(server, SENT, { drawingChanged: true, activeSeconds: 4, strokeCount: 2 });
  assert.deepEqual(server.calls.map(([name]) => name), ["create", "redraw"]);
});

test("if bringing it up to date fails, the save fails", async () => {
  const lost = new ApiError(0, { error: "network", message: "Load failed" });
  const server = fakeServer({ redrawFails: lost });
  await assert.rejects(saveNew(server, { ...SENT, unsure: true }, { drawingChanged: false, activeSeconds: 1, strokeCount: 0 }),
    (error) => error === lost);
});
