/**
 * Tests for web/js/hit-test.js: what a tap of the Pencil in idle mode lands on.
 *
 * What they guard: an annotation is under the Pencil only where its mask is painted (the hole of a
 * ring is not the ring); where annotations overlap, the smallest one wins and, for the same area,
 * the older one, which is the rule the export uses to give a pixel to one annotation; a box is
 * under the Pencil inside its rectangle or near its outline, measured on the display image. Run
 * them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { annotationAt, boxAt } from "../../web/js/hit-test.js";

/**
 * A mask as the saved layer keeps it: where it is on the display image, and 1 for each painted
 * pixel. `rows` is a picture in text: "#" painted, "." not.
 */
function mask(id, area, x0, y0, rows) {
  const width = rows[0].length;
  const inside = Uint8Array.from(rows.join(""), (char) => (char === "#" ? 1 : 0));
  return { id, area, x0, y0, width, height: rows.length, inside };
}

/** A ring: painted all round, with a hole in the middle. */
const ring = mask(1, 8, 10, 20, [
  "###",
  "#.#",
  "###",
]);

// --------------------------------------------------------------------------- annotations

test("a point on a painted pixel of a mask is that annotation", () => {
  assert.equal(annotationAt([ring], 10.2, 20.9), 1);
  assert.equal(annotationAt([ring], 12.99, 22.5), 1, "the last pixel of the last row");
});

test("a point inside the mask's rectangle but on a pixel that is not painted is nothing", () => {
  assert.equal(annotationAt([ring], 11.5, 21.5), null, "the hole of the ring");
});

test("a point outside every mask is nothing, and the right and bottom edges are outside", () => {
  assert.equal(annotationAt([ring], 9.99, 21), null);
  assert.equal(annotationAt([ring], 13, 21), null, "x1 is not included");
  assert.equal(annotationAt([ring], 11, 23), null, "y1 is not included");
  assert.equal(annotationAt([ring], -1, -1), null);
  assert.equal(annotationAt([], 11, 21), null);
});

test("where masks overlap, the smallest area wins, whatever the order of the list", () => {
  const big = mask(5, 400, 0, 0, Array(20).fill("#".repeat(20)));
  const small = mask(9, 4, 4, 4, ["##", "##"]);
  assert.equal(annotationAt([big, small], 4.5, 4.5), 9);
  assert.equal(annotationAt([small, big], 4.5, 4.5), 9);
  assert.equal(annotationAt([big, small], 15, 15), 5, "outside the small one the big one is there");
});

test("for the same area, the lower number (the older annotation) wins, as in the export", () => {
  const older = mask(3, 4, 0, 0, ["##", "##"]);
  const newer = mask(8, 4, 1, 1, ["##", "##"]);
  assert.equal(annotationAt([newer, older], 1.5, 1.5), 3);
  assert.equal(annotationAt([older, newer], 1.5, 1.5), 3);
});

test("the area that counts is the annotation's own, not the size of its rectangle", () => {
  // A long thin diagonal stroke has a big rectangle but few pixels; it is the smaller annotation.
  const diagonal = mask(1, 4, 0, 0, ["#...", ".#..", "..#.", "...#"]);
  const blob = mask(2, 9, 0, 0, ["###", "###", "###"]);
  assert.equal(annotationAt([blob, diagonal], 1.5, 1.5), 1);
});

// --------------------------------------------------------------------------- boxes

const boxA = { box_id: "img_a_b00", xmin: 50, ymin: 50, xmax: 100, ymax: 100 };
const boxB = { box_id: "img_a_b01", xmin: 150, ymin: 50, xmax: 200, ymax: 100 };

test("a point inside a box is that box, and one outside every box is nothing", () => {
  assert.equal(boxAt([boxA, boxB], 75, 75), "img_a_b00");
  assert.equal(boxAt([boxA, boxB], 160, 99.9), "img_a_b01");
  assert.equal(boxAt([boxA, boxB], 125, 75), null);
  assert.equal(boxAt([], 75, 75), null);
});

test("a point just outside a box counts when it is within the slop of its outline", () => {
  assert.equal(boxAt([boxA], 46, 75), null, "no slop: outside");
  assert.equal(boxAt([boxA], 46, 75, 1, 5), "img_a_b00", "4 pixels left of the outline, with 5 of slop");
  assert.equal(boxAt([boxA], 104, 104, 1, 5), "img_a_b00", "near the bottom right corner");
  assert.equal(boxAt([boxA], 106, 75, 1, 5), null, "6 pixels right of it");
});

test("the boxes are in the pixels of the original and the point in those of the display image", () => {
  // At display_scale 0.5 the box (50..100) is drawn at 25..50.
  assert.equal(boxAt([boxA], 30, 30, 0.5), "img_a_b00");
  assert.equal(boxAt([boxA], 75, 75, 0.5), null);
});

test("where boxes overlap the smallest one wins, and for the same size the first in the list", () => {
  const outer = { box_id: "outer", xmin: 0, ymin: 0, xmax: 100, ymax: 100 };
  const inner = { box_id: "inner", xmin: 40, ymin: 40, xmax: 60, ymax: 60 };
  const twin = { box_id: "twin", xmin: 40, ymin: 40, xmax: 60, ymax: 60 };
  assert.equal(boxAt([outer, inner], 50, 50), "inner");
  assert.equal(boxAt([inner, outer], 50, 50), "inner");
  assert.equal(boxAt([outer, inner, twin], 50, 50), "inner");
  assert.equal(boxAt([outer, inner], 10, 10), "outer");
});
