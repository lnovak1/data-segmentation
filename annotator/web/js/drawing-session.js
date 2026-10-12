/**
 * drawing-session.js: drawing one annotation on the image screen, from "Draw" to its save.
 *
 * The image screen (image-screen.js) owns the page: the picture, the toolbar, the sheets. This
 * module owns what happens between "Draw" and the label picker, and nothing on the page:
 *
 *  - **the mode machine** (modes.js): every touch of the Pencil and every drawing button is an
 *    event for `transition`, and this module carries out the effects it answers with (`dispatch`
 *    and `perform` below). That is where "the Pencil paints only in drawing mode" is kept: the
 *    Viewer reports every touch, and only a touch the machine answers with "paint" starts a stroke;
 *  - **the drawing layer** (drawing.js), made with the session and given back when the screen is
 *    left;
 *  - **autosave** (autosave.js): a second after each change the drawing is saved on the iPad as a
 *    *draft*, at once when the screen is left or the page hidden; "Cancel" throws the draft away;
 *    and when the image opens with a draft, the session asks whether to restore it;
 *  - **undo and redo**, from the toolbar and from a quick tap of two fingers;
 *  - **the effort**: how many strokes the drawing took, and how long, from "Draw" (or "Edit
 *    drawing") to the label's "Save", not counting the time the page was hidden (timing.js). Both
 *    go to the server with the drawing, and into its draft, so a reload does not reset them.
 *
 * It shows things through `screen`, three functions the image screen gives it: `show(state)`
 * (what the toolbar should show, `SessionState` below), `say(text)` (a message over the stage) and
 * `ask(sheet)` (a question in a sheet, as ui.js `showSheet` takes it). The rest is the image
 * screen's, through three hooks: the label picker (`onOpenPicker`), saving (`onSave`), and
 * selecting with a tap of the Pencil (`onSelectAt`).
 *
 *     const drawing = startDrawingSession({viewer, width, height, displayScale, draftKey, draftLookup,
 *       signal, onLeave, screen: {show, say, ask}, onOpenPicker, onSelectAt, onSave});
 *     drawButton.onclick = () => drawing.draw();
 *     editButton.onclick = () => drawing.edit(annotation, maskBitmap);
 *     viewer.setOverlayRenderer((ctx, view) => drawing.render(ctx, view));
 *
 * **Saving.** When a label is chosen, the mode machine goes back to idle and asks for "save":
 * `onSave` gets the drawing (`exportCrop`) and two answers, `saved()` and `failed()`, and the
 * session waits for one of them. Meanwhile `ready` is false, so "Draw" (and `edit`) cannot start
 * another drawing on top of the one being sent. `saved()` ends the drawing and throws its draft
 * away; `failed()` takes the expert back to drawing it (modes.js "SAVE_FAILED"), with the drawing
 * and its draft as they were, to try again. Each save is an *attempt*, and its two answers belong
 * to it alone: the first answer counts, and an answer of an attempt that is over (answered
 * already, or followed by another) does nothing, so a late "saved" of a first attempt can never end
 * the drawing while the second one is on its way. The label picker's `choose` and `cancel` belong
 * in the same way to the drawing they were given for.
 *
 * **An upload that may have been kept.** A new drawing keeps its client id from one attempt to the
 * next, and the server keeps the first upload of it that reaches it, answering any later one with
 * that annotation as it is (retry.js has the whole story). So the session keeps count of the
 * changes to the drawing (`revision`) and remembers the uploads that may have reached the server
 * without an answer: `failed({maybeKept: true})` says so (no answer, an abort, a server error),
 * and an upload counts as one from the moment it leaves until it is answered. The draft says so
 * *before* the upload leaves: it is written first, and `onSave` is called once that write is done,
 * so a reload or leaving the screen at any moment of the upload still knows. The next save
 * then tells the screen, in `uncertain`, whether the drawing changed since and the effort since, so
 * that the screen can bring the kept annotation up to date. A refusal of the server
 * (`failed()`) takes the upload off the list again: it was certainly not kept.
 *
 * **Drawing a saved annotation again** (`edit`): the screen hands over the annotation and its mask
 * as the server keeps it (full resolution, cut to `bbox`); the session scales it to the display
 * image (`bbox × display_scale`, geometry.js `bboxToDisplay`), puts it on the layer and goes to
 * drawing mode for that annotation. Its save is then a new version of it (`annotationId`).
 *
 * **Nothing is drawn before the draft check.** The image's draft is looked for as the screen opens
 * (`draftLookup`, asked for together with the picture). Until the answer is in and, if there is a
 * draft, the expert has said what to do with it, `ready` is false and `draw()` does nothing: a draft
 * is never overwritten or thrown away without asking. (An answer that takes more than 3 seconds,
 * which only a broken IndexedDB gives, lets drawing begin anyway: the expert is never locked out.)
 *
 * Like the other plain modules of the page, this one touches the browser (`document`) only inside
 * its functions, never when it is loaded, so that Node can test it (tests/js/drawing-session.test.mjs).
 */

import { clearDraft, getDraft, saveDraft } from "./autosave.js";
import { DrawingLayer } from "./drawing.js";
import { bboxToDisplay } from "./geometry.js";
import { formatDateTime, t } from "./i18n.js";
import { initialState, transition } from "./modes.js";
import { ActiveClock } from "./timing.js";
import { newClientUuid } from "./uuid.js";

/** A draft of the drawing is saved this long (milliseconds) after the last change to it. */
export const AUTOSAVE_MS = 1000;

/** How long the draft check may take before drawing is allowed without its answer (milliseconds). */
export const DRAFT_CHECK_MS = 3000;

/**
 * How long a new drawing's upload waits for its draft to be written (milliseconds) before it goes
 * anyway: only a broken IndexedDB takes that long, and that must not keep the expert from saving.
 */
export const DRAFT_WRITE_MS = 3000;

/** The room around a restored drawing when the view zooms to it, as a share of its size: as wide as it. */
const RESTORE_MARGIN = 1.0;

/**
 * What the toolbar should show, given to `screen.show` whenever it changes.
 *
 * @typedef {object} SessionState
 * @property {"idle" | "drawing" | "labeling"} mode the mode machine's mode
 * @property {"brush" | "lasso" | "eraser"} tool the tool in use
 * @property {boolean} canUndo whether there is a change to undo
 * @property {boolean} canRedo whether there is a change to redo
 * @property {boolean} ready whether a drawing may begin: the draft check has settled and no drawing
 *   is being saved ("Draw" is enabled only then)
 * @property {boolean} saving whether a drawing is on its way to the server (`onSave` has not
 *   answered yet)
 * @property {number | null} annotationId the saved annotation being drawn again (from "Draw" to
 *   the end of its save), or null: a new one, or no drawing at all
 */

/**
 * Start the drawing session of an image screen.
 *
 * @param {object} options
 * @param {import("./viewer.js").Viewer} options.viewer the picture: its Pencil events, its frames,
 *   `clientToImage` and `zoomToRect`
 * @param {number} options.width the display image's size, in its pixels
 * @param {number} options.height
 * @param {number} [options.displayScale] the image's `display_scale`: the display image is the
 *   original times this (for `edit`, whose masks are in the pixels of the original)
 * @param {string} options.draftKey this image's key among the drafts (autosave.js `draftKey`)
 * @param {Promise<object | null>} [options.draftLookup] the draft, looked for as the screen opened
 *   (default: looked for now)
 * @param {AbortSignal} options.signal fires when the screen is left
 * @param {(cleanup: () => void) => void} options.onLeave the screen's: runs `cleanup` when it is left
 * @param {{show: (state: SessionState) => void, say: (text: string) => void,
 *   ask: (sheet: {title: string, text?: string, actions: {label: string, primary?: boolean,
 *   onClick: () => void}[]}) => void}} options.screen how the session shows itself
 * @param {(picker: {annotationId: number | null, choose: (labelId: number, unsure: boolean) => void,
 *   cancel: () => void}) => void} options.onOpenPicker "Finish" with something drawn: open the label
 *   picker for this annotation (null: a new one); it ends with `choose` or `cancel`
 * @param {(x: number, y: number) => void} [options.onSelectAt] a tap of the Pencil outside drawing
 *   mode, at that point of the picture
 * @param {(save: {annotationId: number | null, labelId: number, unsure: boolean, clientUuid: string | null,
 *   activeSeconds: number, strokeCount: number,
 *   uncertain: {drawingChanged: boolean, activeSeconds: number, strokeCount: number} | null,
 *   exportCrop: () => Promise<{blob: Blob, offsetX: number, offsetY: number} | null>,
 *   saved: () => void, failed: (outcome?: {maybeKept?: boolean}) => void}) => void} [options.onSave]
 *   a label was chosen (the machine is idle again): send the drawing (`exportCrop`, in display
 *   pixels) with that label as a new annotation (`annotationId` null, with `clientUuid`) or a new
 *   version of `annotationId`, then answer `saved()` or `failed()` (see "Saving" above), saying with
 *   `maybeKept` whether the server may have kept it all the same. `activeSeconds` and
 *   `strokeCount` are the effort of this drawing; `uncertain` is set when an earlier upload of this
 *   new drawing may have been kept (see "An upload that may have been kept")
 * @param {number} [options.brushSize] the brush size to begin with, in picture pixels
 * @param {{get: Function, save: Function, clear: Function}} [options.drafts] where drafts are kept
 *   (default: autosave.js)
 * @param {() => number} [options.now] the clock, in milliseconds (default `performance.now()`)
 * @returns {{draw: () => void, edit: (annotation: {annotation_id: number, bbox: number[]},
 *   mask: CanvasImageSource & {width: number, height: number}) => boolean, finish: () => void,
 *   cancel: () => void, undo: () => void, redo: () => void,
 *   chooseTool: (tool: "brush" | "lasso" | "eraser") => void, setBrushSize: (px: number) => void,
 *   render: (ctx: CanvasRenderingContext2D, view: {scale: number}) => void}} what the toolbar's
 *   buttons call, `edit` for "Edit drawing", and `render` for the viewer's overlay
 */
export function startDrawingSession({
  viewer,
  width,
  height,
  displayScale = 1,
  draftKey: key,
  draftLookup = null,
  signal,
  onLeave,
  screen,
  onOpenPicker,
  onSelectAt = () => {},
  onSave = () => {},
  brushSize = 12,
  drafts = { get: getDraft, save: saveDraft, clear: clearDraft },
  now = () => performance.now(),
}) {
  let mode = initialState;      // where the mode machine stands: {mode, annotationId}
  // The drawing in hand, from "Draw" (or "Edit drawing") to its end, or null when there is none:
  // {annotationId, clientUuid, strokes, since, revision, uncertain}. `since` is the reading of
  // `clock` it started at; `revision` counts its finished changes (strokes, undo, redo); `uncertain`
  // lists the uploads of it that may have been kept, as {revision, seconds, strokes} at each.
  let session = null;
  let tool = "brush";
  let ready = false;            // the draft check has settled: a drawing may begin
  // The save on its way to the server: one object for each attempt, whose answers count only while
  // it is this one (see "Saving" above); null when nothing is being saved. No drawing may begin
  // while there is one.
  let attempt = null;

  // The time the page is in view (timing.js): paused while it is hidden, see the listener below.
  const clock = new ActiveClock(now(), document.visibilityState !== "hidden");

  // --- the drawing layer: the size of the picture, drawn over it by the viewer (`render`)

  const layer = new DrawingLayer(width, height, {
    toImage: (clientX, clientY) => viewer.clientToImage(clientX, clientY),
    onChange: drawingChanged,
  });
  onLeave(() => layer.destroy());
  layer.setBaseSize(brushSize);

  // --- the Pencil and the fingers (viewer.js reports them all; the mode machine decides)

  const stopListening = [
    viewer.on("pen-down", ({ x, y, event }) => dispatch({ type: "PEN_DOWN" }, { point: { x, y }, event })),
    viewer.on("pen-move", ({ x, y, event }) => {
      // Only in drawing mode; and the layer moves only a stroke that a "paint" began.
      if (mode.mode === "drawing" && layer.pointerMove(event, { x, y })) viewer.requestRender();
    }),
    viewer.on("pen-up", ({ x, y, event }) => {
      // In any mode: a lift only ends the stroke that is open, if there is one (the mode may have
      // changed while the Pencil was down: Finish tapped with the other hand). And the outline of
      // the lasso or the ring of the brush must go, so there is always a frame to draw.
      layer.pointerUp(event, { x, y });
      viewer.requestRender();
    }),
    viewer.on("pen-tap", ({ x, y }) => dispatch({ type: "PEN_TAP", x, y })),
    viewer.on("undo", () => {
      if (mode.mode === "drawing") layer.undo();
    }),
  ];
  onLeave(() => {
    for (const stop of stopListening) stop();
  });

  // --- autosave: a draft a second after each change

  let autosaveTimer = null;
  let draftsAsked = 0;      // how many drafts have been asked for: only the newest one is written
  onLeave(flushAutosave);   // (a change of the last second is saved as the screen closes)

  // The iPad may stop a page that is not in view (another app, the screen locked) without warning,
  // so the draft is saved at once; and the time it is not in view is not counted as work.
  const onVisibilityChange = () => {
    if (document.visibilityState === "hidden") {
      clock.pause(now());
      flushAutosave();
    } else {
      clock.resume(now());
    }
  };
  document.addEventListener("visibilitychange", onVisibilityChange);
  onLeave(() => document.removeEventListener("visibilitychange", onVisibilityChange));

  // --- the draft check, then the toolbar as it starts: idle, "Draw" waiting for the check

  checkDraft(draftLookup ?? drafts.get(key));
  show();

  return { draw, edit, finish, cancel, undo, redo, chooseTool, setBrushSize, render };

  // ------------------------------------------------------------------------- the buttons

  /** "Draw": a new drawing begins, once the draft check has settled and while nothing is being saved. */
  function draw() {
    if (ready && attempt === null) dispatch({ type: "DRAW" });
  }

  /**
   * "Edit drawing": draw a saved annotation again, starting from its mask.
   *
   * The mask is the server's (`GET .../annotations/{a}/mask.png`, decoded): the size of the
   * annotation's `bbox` in the pixels of the original file, white where drawn. It is scaled to the
   * display image, without smoothing, and put on the layer at `bbox × display_scale`, where it is
   * the start of the drawing: undo does not take it away.
   *
   * @param {{annotation_id: number, bbox: [number, number, number, number]}} annotation as the
   *   server lists it
   * @param {CanvasImageSource & {width: number, height: number}} mask its mask, decoded (an
   *   ImageBitmap); the caller closes it afterwards
   * @returns {boolean} whether the drawing began: not before the draft check, nor while another
   *   drawing is in hand or being saved
   */
  function edit(annotation, mask) {
    if (!ready || attempt !== null || mode.mode !== "idle") return false;
    const { x0, y0, x1, y1 } = bboxToDisplay(annotation.bbox, displayScale);
    const scaled = document.createElement("canvas");
    scaled.width = x1 - x0;
    scaled.height = y1 - y0;
    const context = scaled.getContext("2d");
    context.imageSmoothingEnabled = false;      // a pixel of the mask stays drawn or not, never half
    context.drawImage(mask, 0, 0, scaled.width, scaled.height);

    dispatch({ type: "EDIT", annotationId: annotation.annotation_id });
    layer.loadMask(scaled, x0, y0);
    scaled.width = 0;                           // give its memory back (iOS keeps a forgotten canvas)
    scaled.height = 0;
    show();
    viewer.requestRender();
    return true;
  }

  /**
   * "Finish". A lasso the Pencil has not lifted yet is closed (and filled) first, so that the
   * drawing is judged as it will be saved.
   */
  function finish() {
    layer.pointerUp();      // ends the open stroke, if any; it reads no event
    dispatch({ type: "FINISH", maskEmpty: layer.isEmpty() });
  }

  /**
   * "Cancel". A drawing with something in it is thrown away only once the expert says so (the button
   * is next to "Finish": a slip must not lose the work); an empty one is cancelled at once.
   */
  function cancel() {
    if (mode.mode === "drawing" && !layer.isEmpty()) {
      screen.ask({
        title: t("draw.discardQuestion"),
        actions: [
          { label: t("draw.discard"), onClick: () => dispatch({ type: "CANCEL" }) },
          { label: t("draw.keepDrawing"), primary: true, onClick: () => {} },
        ],
      });
      return;
    }
    dispatch({ type: "CANCEL" });
  }

  function undo() {
    layer.undo();
  }

  function redo() {
    layer.redo();
  }

  function chooseTool(name) {
    layer.setTool(name);
    tool = name;
    show();
  }

  function setBrushSize(px) {
    layer.setBaseSize(px);
  }

  /** Draw the drawing over the picture: the viewer's overlay. */
  function render(ctx, view) {
    layer.render(ctx, view);
  }

  // ------------------------------------------------------------------------- the modes (modes.js)

  /**
   * Something happened: ask the mode machine what it means, then do what it says.
   *
   * @param {{type: string}} event see modes.js
   * @param {object} [context] what the effects need beyond the event: the Pencil's `point` and
   *   `event` (for "paint"), or the `draft` a drawing is restored from
   */
  function dispatch(event, context = {}) {
    const before = mode.mode;
    const { state: next, effects } = transition(mode, event);
    mode = next;
    for (const effect of effects) perform(effect, context);
    if (mode.mode !== before) show();
  }

  /** Carry out one effect of the mode machine. */
  function perform(effect, context) {
    switch (typeof effect === "string" ? effect : effect.type) {
      case "start-new":
        begin(null, context.draft?.clientUuid ?? newClientUuid(), context.draft);
        break;
      case "start-edit":
        // (whoever sends EDIT puts the annotation's saved mask on the layer next, with loadMask)
        begin(effect.annotationId, context.draft?.clientUuid ?? null, context.draft);
        break;
      case "paint":
        layer.pointerDown(context.event, context.point);
        if (session !== null) session.strokes += 1;
        viewer.requestRender();
        break;
      case "warn-empty":
        screen.say(t("draw.empty"));
        break;
      case "open-picker": {
        // The picker's answers count only for this drawing, while its picker is the one open.
        const drawing = session;
        const current = () => session === drawing && mode.mode === "labeling";
        onOpenPicker({
          annotationId: mode.annotationId,
          choose: (labelId, unsure) => {
            if (current()) dispatch({ type: "LABEL_CHOSEN", labelId, unsure });
          },
          cancel: () => {
            if (current()) dispatch({ type: "CANCEL" });
          },
        });
        break;
      }
      case "discard":
        endDrawing();
        break;
      case "save":
        startSaving(effect);      // not awaited: it may wait for the draft, and it never rejects
        break;
      case "select-at":
        onSelectAt(effect.x, effect.y);
        break;
      default:
        console.error("drawing session: an effect of the mode machine that nothing carries out:", effect);
    }
  }

  /**
   * A drawing begins: an empty layer and the brush. A drawing restored from its draft goes on with
   * the seconds and strokes the draft kept.
   */
  function begin(annotationId, clientUuid, draft = null) {
    const before = carriedOver(draft);
    session = {
      annotationId,
      clientUuid,
      strokes: before.strokes,
      since: clock.seconds(now()) - before.seconds,
      revision: before.revision,
      uncertain: before.uncertain,
    };
    layer.clear();
    chooseTool("brush");
    viewer.requestRender();
  }

  /** The seconds the drawing has taken so far (the page in view only). */
  function secondsOf(drawing) {
    return clock.seconds(now()) - drawing.since;
  }

  /**
   * The drawing goes to the server (a label was chosen). See "Saving" at the top of this file.
   *
   * A new drawing goes only once its draft says that this upload may be kept (see "An upload that
   * may have been kept"): the draft is written first, which takes a moment and never fails
   * (autosave.js answers false instead of throwing), and `onSave` is called when it is done. The
   * save has begun meanwhile ("Draw" waits for it). If the screen is left, or the drawing or its
   * attempt is over, while the draft is written, nothing is sent: the draft keeps the drawing.
   * A broken IndexedDB may never answer at all; after `DRAFT_WRITE_MS` the drawing goes without
   * waiting any longer, as the draft check does (an expert who cannot save is worse off than one
   * whose draft lacks the mark). A drawing of a saved annotation has no such mark to write, and
   * goes at once.
   *
   * @param {{annotationId: number | null, labelId: number, unsure: boolean}} effect the "save" effect
   */
  async function startSaving(effect) {
    const drawing = session;
    if (drawing === null) return;      // (labeling always has a drawing; this is only a guard)
    const mine = {};                   // this attempt: its answers count only while it is the one on its way
    attempt = mine;
    const upload = { revision: drawing.revision, seconds: secondsOf(drawing), strokes: drawing.strokes };
    const isNew = drawing.annotationId === null;
    const earlier = drawing.uncertain;  // uploads of this drawing before this one that may have been kept
    if (isNew) {
      // From the moment it leaves until the server answers, this upload may be kept too: the draft
      // says so before it leaves, should the screen be left or the page closed during the upload.
      drawing.uncertain = [...earlier, upload];
      await draftWritten();
      if (attempt !== mine || session !== drawing || signal.aborted) return;
    }

    // The first answer of this attempt counts; any other answer of it, or of an attempt before it, does nothing.
    const answer = (then) => (...args) => {
      if (attempt !== mine || session !== drawing) return;
      attempt = null;
      then(...args);
    };
    const failed = answer(({ maybeKept = false } = {}) => {
      if (isNew && !maybeKept) {
        drawing.uncertain = earlier;   // refused: this upload was certainly not kept...
        scheduleAutosave();            // ...and the draft forgets it too
      }
      dispatch({ type: "SAVE_FAILED", annotationId: drawing.annotationId });
    });
    try {
      onSave({
        annotationId: effect.annotationId,
        labelId: effect.labelId,
        unsure: effect.unsure,
        clientUuid: drawing.clientUuid,
        activeSeconds: upload.seconds,
        strokeCount: upload.strokes,
        uncertain: isNew && earlier.length > 0
          ? {
            drawingChanged: earlier.some((before) => before.revision !== upload.revision),
            activeSeconds: upload.seconds - earlier[0].seconds,      // since the first that may have been kept
            strokeCount: upload.strokes - earlier[0].strokes,
          }
          : null,
        exportCrop: () => layer.exportCrop(),
        saved: answer(endDrawing),
        failed,
      });
    } catch (error) {
      // A mistake in the screen's code must not leave "Draw" unusable for good.
      console.error("drawing session: the save could not be started", error);
      failed();
    }
  }

  /** The drawing is over (cancelled, or saved): it and its draft are thrown away. */
  function endDrawing() {
    session = null;
    stopAutosave();
    drafts.clear(key);
    layer.clear();
    show();
    viewer.requestRender();
  }

  /** Tell the screen what the toolbar should show now. */
  function show() {
    screen.show({
      mode: mode.mode,
      tool,
      canUndo: layer.canUndo,
      canRedo: layer.canRedo,
      ready: ready && attempt === null,
      saving: attempt !== null,
      annotationId: session?.annotationId ?? null,
    });
  }

  /** A change to the drawing is finished (a stroke, undo, redo): show it, and save a draft a moment later. */
  function drawingChanged() {
    if (session !== null) session.revision += 1;
    viewer.requestRender();
    show();
    scheduleAutosave();
  }

  // ------------------------------------------------------------------------- autosave (autosave.js)

  function scheduleAutosave() {
    clearTimeout(autosaveTimer);
    autosaveTimer = setTimeout(saveDraftNow, AUTOSAVE_MS);
  }

  function stopAutosave() {
    clearTimeout(autosaveTimer);
    autosaveTimer = null;
  }

  /**
   * Save the draft now, whether or not one is waiting to be saved.
   *
   * @returns {Promise<void>} settles when the draft is written (it never rejects)
   */
  function saveDraftAtOnce() {
    stopAutosave();
    return saveDraftNow();
  }

  /**
   * Save the draft now and wait for it, but no longer than `DRAFT_WRITE_MS` (see `startSaving`).
   *
   * @returns {Promise<void>} settles when the draft is written, or when the time is up
   */
  function draftWritten() {
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        console.warn("Autosave: the draft is taking too long to be written; the drawing is sent without waiting for it.");
        resolve();
      }, DRAFT_WRITE_MS);
      saveDraftAtOnce().then(() => {
        clearTimeout(timer);
        resolve();
      });
    });
  }

  /** Save at once the draft that is waiting to be saved, if one is. */
  function flushAutosave() {
    if (autosaveTimer === null) return;
    stopAutosave();
    saveDraftNow();
  }

  /**
   * Save the drawing in hand as this image's draft (or, if nothing is drawn, throw the draft away).
   * The picture of the drawing is read at once, so this may be called as the screen closes.
   */
  async function saveDraftNow() {
    autosaveTimer = null;
    const drawing = session;
    const asked = ++draftsAsked;
    if (drawing === null) return;
    // (read with the picture, which exportCrop reads before its first await: they go together)
    const seconds = secondsOf(drawing);
    const { revision, uncertain } = drawing;
    let crop;
    try {
      crop = await layer.exportCrop();
    } catch (error) {
      console.warn("Autosave: the drawing could not be made into a picture.", error);
      return;
    }
    // While the picture was being made, the drawing may have been cancelled, or a newer draft asked for.
    if (session !== drawing || asked !== draftsAsked) return;
    if (crop === null) {
      await drafts.clear(key);
      return;
    }
    await drafts.save(key, {
      annotationId: drawing.annotationId,
      clientUuid: drawing.clientUuid,
      offsetX: crop.offsetX,
      offsetY: crop.offsetY,
      png: crop.blob,
      savedAt: new Date().toISOString(),
      activeSeconds: seconds,
      strokeCount: drawing.strokes,
      revision,
      uncertain,
    });
  }

  // ------------------------------------------------------------------------- the draft check

  /**
   * Wait for the draft check's answer. Without a draft, drawing may begin; with one, ask first
   * whether to restore it ("Draw" stays unusable until the expert answers).
   */
  async function checkDraft(lookup) {
    const saved = await answerOf(lookup);
    if (signal.aborted) return;
    if (saved === null || mode.mode !== "idle") {
      becomeReady();
      return;
    }
    screen.ask({
      title: t("draft.question"),
      text: t("draft.when", { when: formatDateTime(saved.savedAt) }),
      actions: [
        {
          label: t("draft.discard"),
          onClick: () => {
            drafts.clear(key);
            becomeReady();
          },
        },
        { label: t("draft.restore"), primary: true, onClick: () => restoreDraft(saved) },
      ],
    });
  }

  /** The draft the lookup finds, or null if it fails or does not answer within DRAFT_CHECK_MS. */
  function answerOf(lookup) {
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        console.warn("Autosave: no answer about a draft of this image; drawing is allowed without it.");
        resolve(null);
      }, DRAFT_CHECK_MS);
      onLeave(() => clearTimeout(timer));
      Promise.resolve(lookup).then(
        (draft) => {
          clearTimeout(timer);
          resolve(draft ?? null);
        },
        () => {
          clearTimeout(timer);
          resolve(null);
        },
      );
    });
  }

  function becomeReady() {
    ready = true;
    show();
  }

  /** Go back to drawing, with the draft's picture on the layer, and zoom to it. */
  async function restoreDraft(saved) {
    let mask;
    try {
      if (!(saved.png instanceof Blob) || !Number.isFinite(saved.offsetX) || !Number.isFinite(saved.offsetY)) {
        throw new TypeError("this is not a draft as this page saves them");
      }
      mask = await createImageBitmap(saved.png);
    } catch (error) {
      console.warn("The unfinished drawing could not be read, and is thrown away.", error);
      screen.say(t("draft.failed"));
      drafts.clear(key);
      becomeReady();
      return;
    }
    if (signal.aborted || mode.mode !== "idle") {
      mask.close?.();
      return;
    }
    const { width: maskWidth, height: maskHeight } = mask;
    ready = true;
    const start = saved.annotationId == null ? { type: "DRAW" } : { type: "EDIT", annotationId: saved.annotationId };
    dispatch(start, { draft: saved });
    layer.loadMask(mask, saved.offsetX, saved.offsetY);
    mask.close?.();
    show();
    viewer.requestRender();
    const { offsetX: x0, offsetY: y0 } = saved;
    viewer.zoomToRect({ x0, y0, x1: x0 + maskWidth, y1: y0 + maskHeight }, RESTORE_MARGIN);
  }
}

/**
 * What a restored drawing goes on from: the seconds, strokes and revision its draft kept, and the
 * uploads of it that may have been kept. A draft saved before these were kept has none of them,
 * and something that is not a sensible value counts as nothing.
 *
 * @param {{activeSeconds?: unknown, strokeCount?: unknown, revision?: unknown, uncertain?: unknown}
 *   | null | undefined} draft
 * @returns {{seconds: number, strokes: number, revision: number,
 *   uncertain: {revision: number, seconds: number, strokes: number}[]}}
 */
function carriedOver(draft) {
  return {
    seconds: positive(draft?.activeSeconds),
    strokes: count(draft?.strokeCount),
    revision: count(draft?.revision),
    uncertain: Array.isArray(draft?.uncertain)
      ? draft.uncertain
        .filter((upload) => upload !== null && typeof upload === "object")
        .map((upload) => ({ revision: count(upload.revision), seconds: positive(upload.seconds), strokes: count(upload.strokes) }))
      : [],
  };
}

/** A number of seconds as it was kept, or 0 for anything that is not one. */
function positive(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
}

/** A count as it was kept, or 0 for anything that is not one. */
function count(value) {
  return Number.isInteger(value) && value > 0 ? value : 0;
}
