/**
 * Tests for web/js/routes.js: the addresses of the screens (the part of the web address after #).
 *
 * The addresses are built in one place (`hashFor`) and read in another (`parseHash`), so the main
 * thing to check is that what is built is read back as it was, even for an image whose file name
 * has spaces or symbols in it. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { hashFor, navigate, parseHash, returnTarget } from "../../web/js/routes.js";
import { captureEvents, setGlobal } from "./helpers.mjs";

// --------------------------------------------------------------------------- reading addresses

test("the empty address, # and #/ are the project picker", () => {
  for (const hash of ["", "#", "#/", "#//"]) {
    assert.deepEqual(parseHash(hash), { name: "projects", params: {}, query: {} }, `"${hash}"`);
  }
});

test("each screen's address is read as that screen", () => {
  assert.equal(parseHash("#/login").name, "login");
  assert.deepEqual(parseHash("#/p/dev"), { name: "project", params: { project: "dev" }, query: {} });
  assert.deepEqual(parseHash("#/p/dev/review"),
    { name: "review", params: { project: "dev" }, query: {} });
  assert.deepEqual(parseHash("#/p/dev/i/img_a"),
    { name: "image", params: { project: "dev", image: "img_a" }, query: {} });
});

test("the labels of a project have an address of their own", () => {
  assert.deepEqual(parseHash("#/p/dev/labels"), { name: "labels", params: { project: "dev" }, query: {} });
  assert.equal(hashFor.labels("dev-plain"), "#/p/dev-plain/labels");
  assert.deepEqual(parseHash(hashFor.labels("a b")).params, { project: "a b" });
});

test("the project's address can say that the queue was just finished", () => {
  assert.equal(hashFor.project("dev", { allDone: true }), "#/p/dev?all-done=1");
  assert.equal(hashFor.project("dev", { allDone: false }), "#/p/dev");
  const parsed = parseHash(hashFor.project("dev", { allDone: true }));
  assert.equal(parsed.name, "project");
  assert.equal(parsed.query["all-done"], "1");
});

test("a trailing slash makes no difference", () => {
  assert.equal(parseHash("#/p/dev/").name, "project");
  assert.equal(parseHash("#/p/dev/review/").name, "review");
});

test("an address that is none of ours is not read", () => {
  for (const hash of ["#/nowhere", "#/p", "#/p/", "#/p//review", "#/p/dev/i", "#/p/dev/i/",
    "#/p/dev/other", "#/p/dev/i/a/b", "#/login/x", "#/p/%E0%A4%A"]) {
    assert.equal(parseHash(hash), null, `"${hash}"`);
  }
});

// --------------------------------------------------------------------------- building addresses

test("what hashFor builds, parseHash reads back, whatever the name of the image", () => {
  for (const image of ["img_a", "a b", "100%", "x#y", "q?z", "ação", "a+b", "(1)", "ünï.cödé"]) {
    const parsed = parseHash(hashFor.image("dev", image));
    assert.deepEqual(parsed.params, { project: "dev", image }, image);
    assert.equal(parsed.name, "image");
  }
});

test("hashFor builds the six addresses", () => {
  assert.equal(hashFor.projects(), "#/");
  assert.equal(hashFor.project("dev-plain"), "#/p/dev-plain");
  assert.equal(hashFor.review("dev"), "#/p/dev/review");
  assert.equal(hashFor.labels("dev"), "#/p/dev/labels");
  assert.equal(hashFor.image("dev", "img a"), "#/p/dev/i/img%20a");
  assert.equal(hashFor.login(), "#/login");
});

test("the login address can carry the address to return to", () => {
  const back = "#/p/dev/i/img%20a";
  const parsed = parseHash(hashFor.login(back));
  assert.equal(parsed.name, "login");
  assert.equal(parsed.query.next, back);
});

test("returnTarget accepts an address of ours, and nothing else", () => {
  assert.equal(returnTarget("#/p/dev/i/img_a"), "#/p/dev/i/img_a");
  assert.equal(returnTarget("#/"), "#/");
  for (const next of [undefined, null, "", "dev", "https://example.com", "javascript:alert(1)",
    "#/login", "#/login?next=%23%2F", "#/nowhere"]) {
    assert.equal(returnTarget(next), null, String(next));
  }
});

// --------------------------------------------------------------------------- going to an address

/** A stand-in for `location`: records what `navigate` does with it. */
function fakeLocation(hash) {
  const location = {
    hash,
    replaced: [],
    replace(target) {
      location.replaced.push(target);
      location.hash = target;
    },
  };
  return location;
}

test("navigate changes the hash of the page", (context) => {
  const location = fakeLocation("#/");
  const events = captureEvents();
  context.after(setGlobal("location", location));
  context.after(events.restore);

  navigate("#/p/dev");

  assert.equal(location.hash, "#/p/dev");
  assert.deepEqual(location.replaced, []);
  assert.deepEqual(events.types, []);          // the browser itself sends hashchange
});

test("navigate can replace the current entry of the history (so Back skips it)", (context) => {
  const location = fakeLocation("#/login");
  context.after(setGlobal("location", location));
  context.after(captureEvents().restore);

  navigate("#/p/dev", { replace: true });

  assert.deepEqual(location.replaced, ["#/p/dev"]);
});

test("navigate to the address the page is already at sends hashchange itself", (context) => {
  // The browser sends nothing when the hash does not change, and a screen that goes to its own
  // address (to start again) would be left standing there.
  const location = fakeLocation("#/p/dev");
  const events = captureEvents();
  context.after(setGlobal("location", location));
  context.after(events.restore);

  navigate("#/p/dev");

  assert.deepEqual(events.types, ["hashchange"]);
  assert.deepEqual(location.replaced, []);
});

test("an empty hash is the same address as #/", (context) => {
  const location = fakeLocation("");
  const events = captureEvents();
  context.after(setGlobal("location", location));
  context.after(events.restore);

  navigate("#/");

  assert.deepEqual(events.types, ["hashchange"]);
});
