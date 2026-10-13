/**
 * ordering.js: the order things are shown in, and what comes next.
 *
 * Three small rules of the image screen, kept apart so that Node can test them
 * (tests/js/ordering.test.mjs):
 *
 *  - the annotations of an image are numbered **#1, #2, ...** in the order they were made (their
 *    `annotation_id`), deleted ones left out. That is also the order of the image's annotations in
 *    the COCO export (annotator/annotator/infrastructure/coco.py sorts them by `id`, which is the
 *    `annotation_id`), so "#2" in the panel is the second annotation of the image in the file. The
 *    export gives each annotation its `id`, not this number: the number is only for the person;
 *  - a label that was just made, or chosen from the near-match question, goes to the **front** of
 *    the label picker's list, where the expert sees it chosen (the server's list puts unused labels
 *    last);
 *  - after "Image done" or "Skip", the **next image** is the first of the queue, passing over the
 *    image just left: a skipped image goes to the end of the queue, and when it is the only one left
 *    it would otherwise open again at once.
 */

/**
 * The annotations of an image with their numbers.
 *
 * @param {{annotation_id: number}[]} annotations as the server lists them (not changed)
 * @returns {{number: number, annotation: object}[]} sorted by `annotation_id`, numbered from 1
 */
export function numberAnnotations(annotations) {
  return [...annotations]
    .sort((a, b) => a.annotation_id - b.annotation_id)
    .map((annotation, index) => ({ number: index + 1, annotation }));
}

/**
 * The list of labels with `label` at the front. An entry with the same `label_id` further down is
 * dropped: the label given is the newer copy (its `n_uses` may have changed).
 *
 * @param {{label_id: number}[]} labels (not changed)
 * @param {{label_id: number}} label
 * @returns {{label_id: number}[]} a new list
 */
export function withLabelFirst(labels, label) {
  return [label, ...labels.filter((other) => other.label_id !== label.label_id)];
}

/**
 * The image to open after leaving `current`.
 *
 * @param {string[]} queue the server's queue (`GET .../queue` `next`): what is left, in order
 * @param {string} current the image just finished or skipped
 * @returns {string | null} null when nothing else is left
 */
export function nextImage(queue, current) {
  return queue.find((imageId) => imageId !== current) ?? null;
}
