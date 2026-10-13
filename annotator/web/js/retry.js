/**
 * retry.js: saving a new annotation again after an answer that never came.
 *
 * Every new drawing gets a client id at "Draw" (uuid.js), and the server keeps **the first upload**
 * with that id that reaches it: any later upload with the same id is answered with that annotation
 * *as it is*, whatever the later one carried (annotator/annotator/application/annotating.py,
 * `Annotating.create`). That is what makes a Save tapped twice one annotation instead of two.
 *
 * It has one trap. An upload can reach the server and be kept without the iPad hearing so: the
 * Wi-Fi drops the answer, the iPad locks halfway, the screen is left during the upload. The iPad
 * then says "not saved" and goes back to the drawing. If the expert now corrects something (a few
 * more strokes, another label, "unsure") and saves again, the server answers with the annotation of
 * the *first* upload, and the corrections would be lost without a word. So:
 *
 *  1. a failure is told apart (`mayHaveBeenKept`): a refusal of the server (a 4xx answer: the
 *     label is gone, the drawing is outside the image...) was certainly not kept; no answer at all,
 *     an aborted request and a server error (5xx) may have been;
 *  2. when an earlier upload of the drawing may have been kept, the answer to the next one is
 *     compared with what that one carries (`followUpNeeded`): another label, another "unsure", or a
 *     drawing that changed since the uncertain upload;
 *  3. if anything differs, the kept annotation is brought up to date with a PUT on the version the
 *     server returned, carrying this save's drawing, label and flag (`saveNew`). The save has
 *     succeeded only when that PUT has.
 *
 * The client id is never changed for a retry: a new one would turn a silent loss into a visible
 * duplicate. What the drawing session knows about the earlier uploads arrives as `uncertain`
 * (drawing-session.js); this file is plain logic, tested in Node (tests/js/retry.test.mjs).
 */

/**
 * Whether a failed save may have been kept by the server all the same.
 *
 * @param {unknown} error what the request threw: an `ApiError` (api.js), an `AbortError`, or a
 *   failure on the iPad before anything was sent
 * @returns {boolean} true for no answer (status 0), an aborted request and a server error (5xx);
 *   false for a refusal (4xx) and for anything that is not an answer of the server
 */
export function mayHaveBeenKept(error) {
  if (error?.name === "AbortError") return true;
  if (error?.name !== "ApiError") return false;
  return error.status === 0 || error.status >= 500;
}

/**
 * Whether the annotation the server kept differs from what this save carries.
 *
 * @param {{label_id: number, unsure: boolean}} kept the annotation as the server returned it
 * @param {{labelId: number, unsure: boolean, drawingChanged: boolean}} save this save's label and
 *   flag, and whether the drawing changed since the upload that may have been kept
 * @returns {boolean}
 */
export function followUpNeeded(kept, { labelId, unsure, drawingChanged }) {
  return drawingChanged || kept.label_id !== labelId || kept.unsure !== unsure;
}

/**
 * Save a new annotation, and bring it up to date if an earlier upload of it may have been kept
 * with other content.
 *
 * @param {{create: Function, redraw: Function}} server the requests of image-api.js
 * @param {{crop: object, clientUuid: string, labelId: number, unsure: boolean, activeSeconds: number,
 *   strokeCount: number}} sent what this save carries (image-api.js `create`)
 * @param {{drawingChanged: boolean, activeSeconds: number, strokeCount: number} | null} uncertain
 *   null when no earlier upload of the drawing may have been kept; otherwise whether the drawing
 *   changed since then, and the effort since then (what a follow-up adds to the kept annotation:
 *   the server already has the effort up to the upload it kept)
 * @returns {Promise<object>} the annotation as the server has it in the end
 * @throws what the requests throw; a failed follow-up fails the save
 */
export async function saveNew(server, sent, uncertain) {
  const kept = await server.create(sent);
  if (uncertain === null || !followUpNeeded(kept, { ...sent, drawingChanged: uncertain.drawingChanged })) return kept;
  return server.redraw(kept, { ...sent, activeSeconds: uncertain.activeSeconds, strokeCount: uncertain.strokeCount });
}
