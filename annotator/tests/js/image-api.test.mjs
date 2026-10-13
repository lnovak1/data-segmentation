/**
 * Tests for web/js/image-api.js: the requests the image screen sends, exactly as the server reads them.
 *
 * The server is strict (annotator/annotator/interfaces/web/expert_api.py): the `meta` of an upload is
 * JSON text inside a multipart form whose whole numbers must be whole numbers and whose flags must
 * be true or false,
 * an update says which version it was based on, a deletion says it in the address. A field with
 * the wrong name or type is a 422, so the shape of each request is what these tests pin down, with
 * a fake `fetch` that writes the requests down (helpers.mjs). Run them with
 * `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { imageApi } from "../../web/js/image-api.js";
import { fakeFetch, jsonResponse } from "./helpers.mjs";

/** An annotation as the server lists it (only what the requests use). */
const ANNOTATION = { annotation_id: 5, version: 3, label_id: 2, unsure: false };

/** A drawing as drawing.js `exportCrop` gives it. */
const CROP = { blob: new Blob(["png"], { type: "image/png" }), offsetX: 52, offsetY: 47 };

/** Fake the server, answering every request with `body`; returns what was asked. */
function serve(t, body = {}) {
  const server = fakeFetch(() => jsonResponse(body));
  t.after(server.restore);
  return server.calls;
}

/** The `meta` part of a multipart request, parsed. */
const metaOf = (call) => JSON.parse(call.init.body.get("meta"));

test("a new annotation is a multipart POST: the PNG as `mask`, and its meta with the client id", async (t) => {
  const calls = serve(t, { annotation_id: 9 });
  const server = imageApi({ project: "dev", imageId: "img a", signal: new AbortController().signal });
  const made = await server.create({
    crop: CROP, clientUuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d", labelId: 2, unsure: true, activeSeconds: 12.5, strokeCount: 4,
  });

  assert.deepEqual(made, { annotation_id: 9 });
  const [call] = calls;
  assert.equal(call.url, "/api/projects/dev/images/img%20a/annotations");
  assert.equal(call.init.method, "POST");
  assert.ok(call.init.body instanceof FormData);
  const mask = call.init.body.get("mask");
  assert.equal(mask.type, "image/png");
  assert.equal(await mask.text(), "png");
  assert.deepEqual(metaOf(call), {
    client_uuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d", offset_x: 52, offset_y: 47, label_id: 2, unsure: true,
    active_seconds: 12.5, stroke_count: 4,
  });
});

test("a drawing made again is a PUT of the annotation: the new PNG, its offsets and the version it was based on", async (t) => {
  const calls = serve(t);
  const server = imageApi({ project: "dev", imageId: "img_a", signal: new AbortController().signal });
  await server.redraw(ANNOTATION, { crop: CROP, labelId: 7, unsure: false, activeSeconds: 3, strokeCount: 1 });

  const [call] = calls;
  assert.equal(call.url, "/api/projects/dev/annotations/5");
  assert.equal(call.init.method, "PUT");
  assert.ok(call.init.body.get("mask") instanceof Blob);
  assert.deepEqual(metaOf(call), {
    base_version: 3, offset_x: 52, offset_y: 47, label_id: 7, unsure: false, active_seconds: 3, stroke_count: 1,
  });
});

test("a new label is a PUT with the meta alone: no mask, so the drawing stays as it is", async (t) => {
  const calls = serve(t);
  const server = imageApi({ project: "dev", imageId: "img_a", signal: new AbortController().signal });
  await server.relabel(ANNOTATION, { labelId: 8, unsure: true });

  const [call] = calls;
  assert.equal(call.url, "/api/projects/dev/annotations/5");
  assert.equal(call.init.method, "PUT");
  assert.equal(call.init.body.get("mask"), null);
  assert.deepEqual(metaOf(call), { base_version: 3, label_id: 8, unsure: true });
});

test("a deletion says the version it was based on in the address", async (t) => {
  const calls = serve(t);
  const server = imageApi({ project: "dev", imageId: "img_a", signal: new AbortController().signal });
  await server.remove(ANNOTATION);
  assert.equal(calls[0].url, "/api/projects/dev/annotations/5?base_version=3");
  assert.equal(calls[0].init.method, "DELETE");
});

test("the links are a JSON PUT with the version and the boxes", async (t) => {
  const calls = serve(t);
  const server = imageApi({ project: "dev", imageId: "img_a", signal: new AbortController().signal });
  await server.link(ANNOTATION, ["img_a_b01"]);
  assert.equal(calls[0].url, "/api/projects/dev/annotations/5/links");
  assert.equal(calls[0].init.method, "PUT");
  assert.deepEqual(JSON.parse(calls[0].init.body), { base_version: 3, box_ids: ["img_a_b01"] });
});

test("a box decision is a JSON POST: wrong_box with its reason, cleared without one", async (t) => {
  const calls = serve(t, []);
  const server = imageApi({ project: "dev", imageId: "img_a", signal: new AbortController().signal });
  await server.decide("img_a_b01", "wrong_box", "artefact");
  await server.decide("img_a_b01", "cleared");
  assert.equal(calls[0].url, "/api/projects/dev/boxes/img_a_b01/decision");
  assert.equal(calls[0].init.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].init.body), { decision: "wrong_box", reason: "artefact" });
  assert.deepEqual(JSON.parse(calls[1].init.body), { decision: "cleared" });
});

test("the image's own requests: open, details, picture, mask, done, skip and the queue", async (t) => {
  const calls = serve(t);
  const signal = new AbortController().signal;
  const server = imageApi({ project: "dev", imageId: "img_a", signal });
  await server.open();
  await server.details();
  await server.picture();
  await server.mask(5);
  await server.done();
  await server.skip();
  await server.queue();
  assert.deepEqual(calls.map((call) => `${call.init.method} ${call.url}`), [
    "POST /api/projects/dev/images/img_a/open",
    "GET /api/projects/dev/images/img_a",
    "GET /api/projects/dev/images/img_a/display.png",
    "GET /api/projects/dev/annotations/5/mask.png",
    "POST /api/projects/dev/images/img_a/done",
    "POST /api/projects/dev/images/img_a/skip",
    "GET /api/projects/dev/queue",
  ]);
  assert.ok(calls.every((call) => call.init.signal === signal), "they stop when the screen is left");
});

test("a heartbeat is not stopped by leaving the screen: the last one is sent as it is left", async (t) => {
  const calls = serve(t);
  const controller = new AbortController();
  const server = imageApi({ project: "dev", imageId: "img_a", signal: controller.signal });
  controller.abort();
  await server.heartbeat(15.5);
  assert.equal(calls[0].url, "/api/projects/dev/images/img_a/heartbeat");
  assert.equal(calls[0].init.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].init.body), { seconds: 15.5 });
  assert.equal(calls[0].init.signal, undefined);
});
