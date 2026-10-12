/**
 * Tests for web/js/ordering.js: the order things are shown in, and what comes next.
 *
 * What they guard: the annotations of an image are numbered #1, #2... in the order they were made,
 * which is the numbering of the export's instance pictures; a label just made or chosen goes to the
 * front of the picker's list, once; and after "Imagem concluída" or "Pular" the next image is the
 * first of the queue that is not the image just left. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { nextImage, numberAnnotations, withLabelFirst } from "../../web/js/ordering.js";

// --------------------------------------------------------------------------- the annotations of an image

test("annotations are numbered from 1 in the order of their ids, as the export numbers its instances", () => {
  const listed = [{ annotation_id: 12 }, { annotation_id: 3 }, { annotation_id: 7 }];
  const rows = numberAnnotations(listed);
  assert.deepEqual(rows.map((row) => [row.number, row.annotation.annotation_id]), [[1, 3], [2, 7], [3, 12]]);
  assert.deepEqual(listed.map((a) => a.annotation_id), [12, 3, 7], "the list given is not reordered");
  assert.deepEqual(numberAnnotations([]), []);
});

test("after a deletion the numbers close up, as the instances of a new export do", () => {
  const rows = numberAnnotations([{ annotation_id: 3 }, { annotation_id: 12 }]);
  assert.deepEqual(rows.map((row) => row.number), [1, 2]);
});

// --------------------------------------------------------------------------- the labels of the picker

test("a label goes to the front of the list, and an older copy of it is dropped", () => {
  const labels = [
    { label_id: 1, name: "Cárie", n_uses: 4 },
    { label_id: 2, name: "Restauração", n_uses: 1 },
  ];
  const fresh = { label_id: 2, name: "Restauração", n_uses: 2 };
  assert.deepEqual(withLabelFirst(labels, fresh), [fresh, labels[0]]);
  assert.deepEqual(labels.map((label) => label.label_id), [1, 2], "the list given is not changed");

  const created = { label_id: 9, name: "Lesão", n_uses: 0 };
  assert.deepEqual(withLabelFirst(labels, created).map((label) => label.label_id), [9, 1, 2]);
  assert.deepEqual(withLabelFirst([], created), [created]);
});

// --------------------------------------------------------------------------- the next image

test("the next image is the first of the queue", () => {
  assert.equal(nextImage(["img_c", "img_a", "img_b"], "img_x"), "img_c");
});

test("the image just left is passed over: a skipped image that is the only one left is not reopened", () => {
  assert.equal(nextImage(["img_c", "img_a"], "img_c"), "img_a");
  assert.equal(nextImage(["img_c"], "img_c"), null);
});

test("an empty queue has no next image", () => {
  assert.equal(nextImage([], "img_a"), null);
});
