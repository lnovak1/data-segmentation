/**
 * image-api.js: every request of the image screen, written once, in the shape the server wants.
 *
 * The image screen decides *what* to do; this module knows *how to ask*. The server is strict
 * (annotator/annotator/interfaces/web/expert_api.py): a drawing is uploaded as a multipart form
 * with the PNG as `mask` and a JSON text as `meta`; a change to an annotation says which version
 * it was based on
 * (`base_version`), so that a change made elsewhere in the meantime is not overwritten (409
 * `version_conflict`); whole numbers must be whole numbers and flags true or false. Every request
 * of one screen is listed here, so that the shapes can be checked in Node (tests/js/image-api.test.mjs):
 *
 *     open()                  POST .../images/{i}/open           the expert starts on the image
 *     details()               GET  .../images/{i}                size, status, boxes, annotations
 *     picture()               GET  .../images/{i}/display.png    the picture to draw on
 *     mask(id)                GET  .../annotations/{a}/mask.png  an annotation's mask (full resolution)
 *     create(drawing)         POST .../images/{i}/annotations    a new annotation
 *     redraw(a, drawing)      PUT  .../annotations/{a}           a new drawing of `a`
 *     relabel(a, choice)      PUT  .../annotations/{a}           a new label or unsure flag, no drawing
 *     remove(a)               DELETE .../annotations/{a}?base_version=N
 *     link(a, boxIds)         PUT  .../annotations/{a}/links
 *     decide(box, decision)   POST .../boxes/{b}/decision        "wrong_box" with a reason, or "cleared"
 *     done(), skip()          POST .../images/{i}/done | skip
 *     queue()                 GET  .../queue                     what is left to do
 *     heartbeat(seconds)      POST .../images/{i}/heartbeat      time spent on the image
 *
 * All of them stop when the screen is left (they are given its `signal`), except the heartbeat:
 * the last one is sent *as* the screen is left, and must still arrive.
 */

import { api, apiPath } from "./api.js";

/**
 * The requests of one image screen.
 *
 * @param {object} options
 * @param {string} options.project
 * @param {string} options.imageId
 * @param {AbortSignal} options.signal the screen's
 */
export function imageApi({ project, imageId, signal }) {
  const image = (...more) => apiPath("projects", project, "images", imageId, ...more);
  const annotation = (id, ...more) => apiPath("projects", project, "annotations", String(id), ...more);

  return {
    open: () => api(image("open"), { method: "POST", signal }),
    details: () => api(image(), { signal }),
    picture: () => api(image("display.png"), { signal }),
    mask: (id) => api(annotation(id, "mask.png"), { signal }),

    /**
     * A new annotation.
     *
     * @param {{crop: {blob: Blob, offsetX: number, offsetY: number}, clientUuid: string, labelId: number,
     *   unsure: boolean, activeSeconds: number, strokeCount: number}} drawing `crop` is drawing.js
     *   `exportCrop`, in display pixels; `clientUuid` makes a save sent twice one annotation
     * @returns {Promise<object>} the annotation, as the server lists it
     */
    create: ({ crop, clientUuid, labelId, unsure, activeSeconds, strokeCount }) =>
      api(image("annotations"), {
        method: "POST",
        form: upload(crop, {
          client_uuid: clientUuid,
          offset_x: crop.offsetX,
          offset_y: crop.offsetY,
          label_id: labelId,
          unsure,
          active_seconds: activeSeconds,
          stroke_count: strokeCount,
        }),
        signal,
      }),

    /**
     * A new drawing of an annotation (and its label and flag, which the picker chose again).
     *
     * @param {{annotation_id: number, version: number}} saved the annotation as the screen knows it:
     *   its version is the one the change is based on
     * @param {{crop: {blob: Blob, offsetX: number, offsetY: number}, labelId: number, unsure: boolean,
     *   activeSeconds: number, strokeCount: number}} drawing
     */
    redraw: (saved, { crop, labelId, unsure, activeSeconds, strokeCount }) =>
      api(annotation(saved.annotation_id), {
        method: "PUT",
        form: upload(crop, {
          base_version: saved.version,
          offset_x: crop.offsetX,
          offset_y: crop.offsetY,
          label_id: labelId,
          unsure,
          active_seconds: activeSeconds,
          stroke_count: strokeCount,
        }),
        signal,
      }),

    /** A new label or unsure flag only: the form has no `mask`, so the drawing stays as it is. */
    relabel: (saved, { labelId, unsure }) =>
      api(annotation(saved.annotation_id), {
        method: "PUT",
        form: upload(null, { base_version: saved.version, label_id: labelId, unsure }),
        signal,
      }),

    remove: (saved) =>
      api(`${annotation(saved.annotation_id)}?base_version=${encodeURIComponent(saved.version)}`, { method: "DELETE", signal }),

    link: (saved, boxIds) =>
      api(annotation(saved.annotation_id, "links"), {
        method: "PUT",
        json: { base_version: saved.version, box_ids: boxIds },
        signal,
      }),

    /**
     * The expert's verdict on a box.
     *
     * @param {string} boxId
     * @param {"wrong_box" | "cleared"} decision
     * @param {string} [reason] "healthy", "restoration", "artefact" or "other", with "wrong_box"
     * @returns {Promise<object[]>} the status of every box of the image, as `details().boxes` has it
     */
    decide: (boxId, decision, reason) =>
      api(apiPath("projects", project, "boxes", boxId, "decision"), {
        method: "POST",
        json: reason === undefined ? { decision } : { decision, reason },
        signal,
      }),

    done: () => api(image("done"), { method: "POST", signal }),
    skip: () => api(image("skip"), { method: "POST", signal }),
    queue: () => api(apiPath("projects", project, "queue"), { signal }),

    /** Not given the screen's signal: see the top of this file. */
    heartbeat: (seconds) => api(image("heartbeat"), { method: "POST", json: { seconds } }),
  };
}

/**
 * The form of an upload: the `meta` as JSON text, and the drawing's PNG as `mask` when there is one.
 *
 * @param {{blob: Blob} | null} crop
 * @param {object} meta
 * @returns {FormData}
 */
function upload(crop, meta) {
  const form = new FormData();
  if (crop !== null) form.append("mask", crop.blob, "mask.png");
  form.append("meta", JSON.stringify(meta));
  return form;
}
