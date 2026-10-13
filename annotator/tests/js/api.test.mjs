/**
 * Tests for web/js/api.js: the one function through which the page talks to the server.
 *
 * `fetch` is replaced by a fake (see helpers.mjs), so no server is needed. The tests pin what the
 * other screens count on: the JSON content type the server insists on, ApiError with the status and
 * the body, and the "auth-required" event on a 401. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { ADMIN_LOGIN_PATH, ApiError, LOGIN_PATH, api, apiPath, isUnauthorized } from "../../web/js/api.js";
import { captureEvents, fakeFetch, jsonResponse } from "./helpers.mjs";

test("a GET gives back the parsed JSON, and sends the session cookie", async (context) => {
  const net = fakeFetch(() => jsonResponse([{ name: "dev" }]));
  context.after(net.restore);

  assert.deepEqual(await api("/api/projects"), [{ name: "dev" }]);

  assert.equal(net.calls[0].url, "/api/projects");
  assert.equal(net.calls[0].init.method, "GET");
  assert.equal(net.calls[0].init.credentials, "same-origin");
});

test("a JSON body is sent as application/json, which the server insists on", async (context) => {
  const net = fakeFetch(() => jsonResponse({ annotator: "Pai" }));
  context.after(net.restore);

  await api(LOGIN_PATH, { method: "POST", json: { passcode: "1234", annotator: "Pai" } });

  const { init } = net.calls[0];
  assert.equal(init.method, "POST");
  assert.equal(init.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(init.body), { passcode: "1234", annotator: "Pai" });
});

test("a form is sent as it is, without a Content-Type: the browser adds the multipart one", async (context) => {
  const net = fakeFetch(() => jsonResponse({ ok: true }));
  context.after(net.restore);
  const form = new FormData();
  form.append("meta", "{}");

  await api("/api/projects/dev/images/img_a/annotations", { method: "POST", form });

  const { init } = net.calls[0];
  assert.equal(init.body, form);
  assert.equal(init.headers?.["Content-Type"], undefined);
});

test("a request without a body sends none (open, skip, done)", async (context) => {
  const net = fakeFetch(() => jsonResponse({ status: "in_progress" }));
  context.after(net.restore);

  await api("/api/projects/dev/images/img_a/open", { method: "POST" });

  assert.equal(net.calls[0].init.body, undefined);
  assert.equal(net.calls[0].init.headers, undefined);
});

test("an abort signal is handed to fetch", async (context) => {
  const net = fakeFetch(() => jsonResponse({}));
  context.after(net.restore);
  const controller = new AbortController();

  await api("/api/projects", { signal: controller.signal });

  assert.equal(net.calls[0].init.signal, controller.signal);
});

test("an error status throws ApiError with the status and the JSON body", async (context) => {
  const net = fakeFetch(() =>
    jsonResponse({ error: "version_conflict", message: "stale", current_version: 3 }, 409));
  context.after(net.restore);

  await assert.rejects(api("/api/projects/dev/annotations/7", { method: "PUT" }), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.name, "ApiError");
    assert.equal(error.status, 409);
    assert.equal(error.body.error, "version_conflict");
    assert.equal(error.body.current_version, 3);
    assert.equal(error.message, "stale");
    return true;
  });
});

test("a 401 announces auth-required, once, and still throws", async (context) => {
  const net = fakeFetch(() =>
    jsonResponse({ error: "unauthorized", message: "log in first" }, 401));
  const events = captureEvents();
  context.after(net.restore);
  context.after(events.restore);

  await assert.rejects(api("/api/projects"), (error) => isUnauthorized(error));

  assert.deepEqual(events.types, ["auth-required"]);
});

test("a 401 from the login is a wrong passcode, not a lost session: no event", async (context) => {
  const net = fakeFetch(() =>
    jsonResponse({ error: "wrong_passcode", message: "the passcode is wrong" }, 401));
  const events = captureEvents();
  context.after(net.restore);
  context.after(events.restore);

  await assert.rejects(api(LOGIN_PATH, { method: "POST", json: { passcode: "x", annotator: "a" } }),
    (error) => error.status === 401 && error.body.error === "wrong_passcode");

  assert.deepEqual(events.types, []);
});

test("a 401 from the admin login is a wrong passcode too: no event", async (context) => {
  const net = fakeFetch(() =>
    jsonResponse({ error: "wrong_passcode", message: "the passcode is wrong" }, 401));
  const events = captureEvents();
  context.after(net.restore);
  context.after(events.restore);

  assert.equal(ADMIN_LOGIN_PATH, "/api/admin/login");
  await assert.rejects(api(ADMIN_LOGIN_PATH, { method: "POST", json: { passcode: "x" } }),
    (error) => error.status === 401 && error.body.error === "wrong_passcode");

  assert.deepEqual(events.types, []);
});

test("a 401 from any other admin address is a lost session: the event", async (context) => {
  const net = fakeFetch(() =>
    jsonResponse({ error: "unauthorized", message: "log in first: POST /api/admin/login" }, 401));
  const events = captureEvents();
  context.after(net.restore);
  context.after(events.restore);

  await assert.rejects(api("/api/admin/projects"), (error) => isUnauthorized(error));

  assert.deepEqual(events.types, ["auth-required"]);
});

test("a write without anything to say still sends a JSON body, as the admin's server insists", async (context) => {
  // Every admin write must say it is JSON (the server answers 415 otherwise): the admin page passes `json: {}`
  // for a refresh or a delete, and api() sends the header with it.
  const net = fakeFetch(() => jsonResponse({}));
  context.after(net.restore);

  await api("/api/admin/projects/dev", { method: "DELETE", json: {} });

  const { init } = net.calls[0];
  assert.equal(init.method, "DELETE");
  assert.equal(init.headers["Content-Type"], "application/json");
  assert.equal(init.body, "{}");
});

test("other errors do not announce auth-required", async (context) => {
  const net = fakeFetch(() => jsonResponse({ error: "too_many_attempts", message: "wait" }, 429));
  const events = captureEvents();
  context.after(net.restore);
  context.after(events.restore);

  await assert.rejects(api("/api/projects"), (error) => error.status === 429);

  assert.deepEqual(events.types, []);
});

test("isUnauthorized is true for a 401 ApiError only", () => {
  assert.equal(isUnauthorized(new ApiError(401, { error: "unauthorized" })), true);
  assert.equal(isUnauthorized(new ApiError(404, { error: "not_found" })), false);
  assert.equal(isUnauthorized(new Error("401")), false);
  assert.equal(isUnauthorized(undefined), false);
});

test("a network that is down is an ApiError with status 0", async (context) => {
  const net = fakeFetch(() => {
    throw new TypeError("Failed to fetch");
  });
  context.after(net.restore);

  await assert.rejects(api("/api/projects"), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 0);
    assert.equal(error.body.error, "network");
    return true;
  });
});

test("a request that was aborted stays an AbortError: nobody is waiting for the answer", async (context) => {
  const net = fakeFetch(() => {
    throw new DOMException("The operation was aborted.", "AbortError");
  });
  context.after(net.restore);

  await assert.rejects(api("/api/projects"), (error) => error.name === "AbortError");
});

test("an error answer that is not JSON still gives an ApiError with a message", async (context) => {
  const net = fakeFetch(() =>
    new Response("<html>Bad gateway</html>", {
      status: 502,
      statusText: "Bad Gateway",
      headers: { "Content-Type": "text/html" },
    }));
  context.after(net.restore);

  await assert.rejects(api("/api/projects"), (error) => {
    assert.equal(error.status, 502);
    assert.equal(error.body.error, "http_error");
    assert.equal(error.body.message, "Bad Gateway");
    return true;
  });
});

test("a good answer that is not JSON (a picture) comes back as a Blob", async (context) => {
  const net = fakeFetch(() =>
    new Response(new Uint8Array([137, 80, 78, 71]), {
      status: 200,
      headers: { "Content-Type": "image/png" },
    }));
  context.after(net.restore);

  const picture = await api("/api/projects/dev/images/img_a/display.png");

  assert.ok(picture instanceof Blob);
  assert.equal(picture.size, 4);
  assert.equal(picture.type, "image/png");
});

test("apiPath builds an address from parts and encodes each one", () => {
  assert.equal(apiPath("projects"), "/api/projects");
  assert.equal(apiPath("projects", "dev", "queue"), "/api/projects/dev/queue");
  // an image id is a file name: it may hold spaces, # or ?, which must not change the address
  assert.equal(apiPath("projects", "dev", "images", "a b#c?d/e"),
    "/api/projects/dev/images/a%20b%23c%3Fd%2Fe");
});
