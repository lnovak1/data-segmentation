/**
 * Tests for web/js/panel.js: the part of the annotations panel that needs no browser.
 *
 * The panel itself is made of page elements and is checked in a browser. What is tested here is
 * what a row says about where the annotation belongs: the box it is linked to, "adicionada" when the
 * project has boxes and it is in none, and nothing in a project without boxes. Run the tests with
 * `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { setLang } from "../../web/js/i18n.js";
import { linkText } from "../../web/js/panel.js";

test.before(() => setLang("pt"));

test("an annotation linked to a box says the box; to several, all of them", () => {
  assert.equal(linkText({ source: "box", linked_boxes: ["img_a_b00"] }), "img_a_b00");
  assert.equal(linkText({ source: "box", linked_boxes: ["img_a_b00", "img_a_b01"] }), "img_a_b00, img_a_b01");
});

test("an annotation in no box of a project with boxes is one the expert added", () => {
  assert.equal(linkText({ source: "expert_added", linked_boxes: [] }), "adicionada");
});

test("in a project without boxes nothing is said", () => {
  assert.equal(linkText({ source: null, linked_boxes: [] }), null);
});
