/**
 * image-screen.js: one image. Where the expert works: the picture with its boxes and its saved
 * annotations, drawing with the Pencil, the labels, the boxes' verdicts, and finishing the image.
 *
 * When the screen opens it asks the server (image-api.js has every request of this screen) for
 * three things: `POST .../open` (the expert starts on the image: it becomes "in progress"; one that
 * is done stays done), then `GET .../images/{i}` (size, status, boxes and annotations, read after
 * the "open" so that the status is the one after it), and at once `display.png`, the picture, which
 * takes the longest; and it looks on the iPad for an unfinished drawing of the image (autosave.js).
 * Then the screen is drawn:
 *
 *  - **The stage** (viewer.js): the picture, which one finger moves and two fingers zoom. Over it,
 *    the saved annotations in their labels' colours (saved-layer.js), the drawing in progress
 *    (drawing-session.js), and the boxes: dashed lines, yellow while a box still has to be dealt
 *    with, green once it is resolved.
 *  - **The toolbar, idle**: Draw · Next box · Previous box · Hide/Show boxes · Adjustments · Image
 *    done · Skip. A **selected box** adds its name and "Wrong box" (or "Undo" for a box flagged
 *    wrong) at the end. **Drawing**: the tools of the drawing session (image-tools.js).
 *  - **The annotations panel** at the right (panel.js): a row per annotation, its actions under the
 *    selected one.
 *
 * **Selecting.** One thing is selected at a time: an annotation, a box, or nothing. A row of the
 * panel, or a tap of the Pencil on an annotation, selects that annotation: the view zooms to it and
 * the others fade (saved-layer.js). Elsewhere, a tap of the Pencil on a box (inside it, or on its
 * outline) selects the box, and on nothing clears the selection (hit-test.js says what is where).
 * "Next box" and "Previous box" select the box they zoom to.
 *
 * **Drawing and saving.** "Draw" begins a drawing; "Finish" opens the label picker
 * (label-picker.js); its "Save" sends the drawing (`onSave` below): a new annotation, or a new
 * version of the one being drawn again. While it is on its way, "Draw" and the rest wait. If the
 * server keeps it, the panel and the picture show it, and the drawing gives way to it; if not, the
 * expert is back in drawing mode with the drawing as it was, and the message says why.
 *
 * **Changes to saved annotations** (the panel's actions, the box verdicts) are one request each,
 * then the image's data is read again (`refresh`), so the boxes' colours, the panel and "Image
 * done" always say what the server says. While a change is on its way the other buttons wait. A
 * change refused because the annotation was changed elsewhere (409 `version_conflict`) is said
 * ("Esta anotação foi alterada em outro lugar — recarregar"), and the data is read again.
 *
 * **Finishing.** "Image done" can be tapped when every box is resolved (a box has an annotation, or
 * was flagged wrong); "Skip" puts the image at the end of the queue. Either way the next image of
 * the queue opens, or, when nothing is left, the project screen with "Tudo concluído!". An image
 * opened from the review list stays done (the server keeps it so); it shows "Concluída", "Image
 * done" confirms it again, and "Skip" is not offered (a finished image is not in the queue). A
 * correction that leaves one of its boxes unresolved (an annotation deleted, unlinked or drawn
 * into another box, a "wrong box" taken back) sends it back to the queue: the server does that
 * with the change, the data read again says so, and the screen tells the expert ("image.reopened")
 * and stops showing it as done.
 *
 * **The time spent** on the image is sent to the server every 30 seconds while the page is in view
 * (timing.js heartbeat), and once more as the screen is left.
 *
 * **Leaving the screen.** Each thing that has to be let go of (the picture, the viewer, the layers,
 * the timers, the listeners) is handed to `onLeave` as soon as it is made, so that a failure halfway
 * through the setup still lets go of everything made before it.
 *
 * **The language buttons are hidden on this screen** (app.css). Changing the language draws the
 * current screen again, which here would throw away the picture, the zoom and a drawing in
 * progress. Texts are written in the language in use when the screen opens.
 *
 * **The page must not zoom.** iPad Safari ignores `user-scalable=no`, so the page could zoom itself
 * under the expert's pinch and double tap, and a zoomed page can push "Concluir" or "Salvar" off
 * the screen (a Home Screen app has no reload to undo it). Three guards keep it still while this
 * screen is shown: `blockPageZoom` refuses the pinch and the double tap on the stage,
 * `blockPageGestures` refuses a pinch anywhere on the page (one that starts on the toolbar or the
 * panel), and app.css gives the whole screen `touch-action: pan-x pan-y`, which takes the zoom,
 * the double tap's included, away from the toolbar and the panel and still lets the list scroll.
 */

import { ApiError } from "./api.js";
import { draftKey, getDraft } from "./autosave.js";
import { startDrawingSession } from "./drawing-session.js";
import { errorText } from "./errors.js";
import { bboxToDisplay, boxToRect, nextBoxIndex } from "./geometry.js";
import { boxAt } from "./hit-test.js";
import { t } from "./i18n.js";
import { imageApi } from "./image-api.js";
import { adjustmentsPanel, drawingToolbar } from "./image-tools.js";
import { openLabelPicker } from "./label-picker.js";
import { nextImage, numberAnnotations } from "./ordering.js";
import { annotationsPanel } from "./panel.js";
import { mayHaveBeenKept, saveNew } from "./retry.js";
import { hashFor, navigate } from "./routes.js";
import { SavedLayer } from "./saved-layer.js";
import { loadAdjustments, rememberedName, saveAdjustments } from "./storage.js";
import { startHeartbeat } from "./timing.js";
import { el, showSheet } from "./ui.js";
import { Viewer } from "./viewer.js";

/** The room around a box or an annotation zoomed to, as a share of its size on each side: as wide as it. */
const ZOOM_MARGIN = 1.0;

/** How long a message over the stage ("Box 2 of 5") stays, in milliseconds... */
const MESSAGE_MS = 2500;

/** ...and one about a problem, which has to be read. */
const PROBLEM_MS = 6000;

/** A second tap within this many milliseconds of the first is a double tap. */
const DOUBLE_TAP_MS = 300;

/** How far outside a box's outline a tap of the Pencil still selects the box, in screen pixels. */
const BOX_TAP_SLOP = 12;

/** The selected box is drawn with a light band under its dashed line, this many screen pixels wide. */
const SELECTED_BOX = Object.freeze({ color: "rgba(255, 255, 255, 0.85)", width: 6 });

/**
 * The brush size chosen last. It is kept while the page is open, so that the next image starts with
 * the size the expert settled on (a reload starts again from 12).
 */
let brushSize = 12;

// --------------------------------------------------------------------------- the page must not zoom

/**
 * Keep Safari from zooming the page when the expert pinches or double taps the stage.
 *
 * The `viewport` of index.html says `user-scalable=no`, but iOS has ignored that since iOS 10 (so
 * that people who need to zoom still can). What works is to refuse the events that start the zoom:
 *
 *  - `gesturestart`, `gesturechange` and `gestureend` are Safari's own events for a pinch or a
 *    rotation of two fingers. Cancelling them keeps the page still; the pinch is still seen by
 *    viewer.js, which reads the fingers one by one (pointer events) and zooms the *picture*.
 *  - Two taps in a row that are 300 ms or less apart are the double tap that zooms. Cancelling the
 *    second `touchend` stops it.
 *
 * (The stage also has `touch-action: none` in app.css, which tells the browser to leave all
 * touches to the page.) The listeners are not *passive*, because a passive listener may not cancel
 * anything.
 *
 * @param {EventTarget} stage the element that holds the picture
 * @returns {() => void} call it to take the listeners off, when the screen is left
 */
export function blockPageZoom(stage) {
  const options = { passive: false };
  const refuse = (event) => event.preventDefault();
  let lastTouchEnd = -Infinity;
  const refuseDoubleTap = (event) => {
    if (event.timeStamp - lastTouchEnd <= DOUBLE_TAP_MS) event.preventDefault();
    lastTouchEnd = event.timeStamp;
  };

  const gestures = ["gesturestart", "gesturechange", "gestureend"];
  for (const type of gestures) stage.addEventListener(type, refuse, options);
  stage.addEventListener("touchend", refuseDoubleTap, options);

  return () => {
    for (const type of gestures) stage.removeEventListener(type, refuse, options);
    stage.removeEventListener("touchend", refuseDoubleTap, options);
  };
}

/**
 * Keep Safari from zooming the page with a pinch that starts anywhere, not only on the stage: on the
 * toolbar, the panel of annotations or a message, while the image screen is shown.
 *
 * Safari's `gesturestart`, `gesturechange` and `gestureend` (see `blockPageZoom`) reach the document
 * from wherever the fingers are, so refusing them there covers the whole page. The double tap is
 * *not* refused here, unlike on the stage: refusing the second of two quick taps would also swallow
 * the second tap of a button tapped twice ("Próxima caixa", twice). app.css takes the double-tap zoom
 * away from the toolbar and the panel instead (`touch-action` on the image screen), which leaves the
 * taps alone.
 *
 * @param {EventTarget} page the document
 * @returns {() => void} call it to take the listeners off, when the screen is left
 */
export function blockPageGestures(page) {
  const options = { passive: false };      // a passive listener may not cancel anything
  const refuse = (event) => event.preventDefault();
  const gestures = ["gesturestart", "gesturechange", "gestureend"];
  for (const type of gestures) page.addEventListener(type, refuse, options);
  return () => {
    for (const type of gestures) page.removeEventListener(type, refuse, options);
  };
}

// --------------------------------------------------------------------------- the screen

/** @param {import("./main.js").ScreenContext} context */
export async function imageScreen({ root, params, signal, onLeave }) {
  const { project, image: imageId } = params;
  const key = draftKey(project, imageId);      // where this image's unfinished drawing is kept (autosave.js)
  const server = imageApi({ project, imageId, signal });

  // The unfinished drawing is looked for at once, together with the requests: "Draw" waits for the
  // answer (drawing-session.js), and it should not have to wait long.
  const draftLookup = getDraft(key);
  const [info, picture] = await Promise.all([
    server.open().then(() => server.details()),
    server.picture(),
  ]);
  const bitmap = await createImageBitmap(picture);

  // If the person left while the picture was being decoded, nothing may be started now: there would
  // be nobody to clean it up (the cleanups of a screen are run once, when it is left).
  if (signal.aborted) {
    bitmap.close?.();
    return;
  }
  // From here on, each thing that must be let go of is handed to onLeave as soon as it is made. (The
  // cleanups run last-registered first: the page is made quiet first, and the memory freed last.)
  onLeave(() => bitmap.close?.());

  const scale = info.display_scale;
  const annotator = rememberedName();
  const hasBoxes = info.boxes.length > 0;
  const state = {
    status: info.status,
    boxes: info.boxes,              // as the server last gave them: {box_id, xmin..., decision, resolved}
    annotations: info.annotations,  // the live ones, as the server last listed them
    selection: null,                // {kind: "annotation", id} or {kind: "box", id}, or null
    currentBox: -1,                 // where "Next box" and "Previous box" count from; -1: no box yet
    boxesVisible: true,
    adjustments: loadAdjustments(annotator, project),
    session: null,                  // what the drawing session last said (drawing-session.js SessionState)
    busy: false,                    // a change of this screen's is on its way to the server
  };

  // --- the pieces of the page

  const canvas = el("canvas", { role: "img", "aria-label": t("image.canvas", { image: imageId }) });
  const stage = el("div", { class: "stage" }, canvas);
  onLeave(blockPageZoom(stage));
  onLeave(blockPageGestures(document));      // the toolbar and the panel too (see the top of this file)
  const message = el("p", { class: "stage-message", role: "status", hidden: true });
  const adjustments = adjustmentsPanel(state.adjustments, (changed) => {
    state.adjustments = changed;
    viewer.setAdjustments(changed);
    saveAdjustments(annotator, project, changed);
  });

  const button = (label, onClick, { primary = false, disabled = false, hidden = false } = {}) =>
    el("button", { class: primary ? "btn btn-primary" : "btn", type: "button", disabled, hidden, onclick: onClick }, label);

  // The idle toolbar. "Draw" starts unusable: the drawing session enables it.
  const drawButton = button(t("draw.start"), () => startDrawing(), { primary: true, disabled: true });
  const toggleBoxes = button(t("image.hideBoxes"), () => setBoxesVisible(!state.boxesVisible));
  const boxCount = el("span", { class: "toolbar-note" });
  const adjustButton = el("button", {
    class: "btn",
    type: "button",
    "aria-expanded": "false",
    "aria-controls": adjustments.panel.id,
    onclick: () => {
      adjustments.panel.hidden = !adjustments.panel.hidden;
      adjustButton.setAttribute("aria-expanded", String(!adjustments.panel.hidden));
    },
  }, t("image.adjustments"));
  const doneButton = button(t("image.done"), () => finishImage());
  // a finished image (opened from the review list) is not in the queue: there is nothing to skip
  const skipButton = button(t("image.skip"), () => skipImage(), { hidden: state.status === "done" });
  const doneBadge = el("span", { class: "badge", hidden: state.status !== "done" }, t("image.statusDone"));
  const boxNote = el("span", { class: "toolbar-note" });
  const wrongBoxButton = button(t("box.wrong"), () => askWrongBox());
  const clearBoxButton = button(t("box.clear"), () => decide(selectedBox(), "cleared"));
  const boxTools = el("div", { class: "toolbar-group box-tools", hidden: true }, boxNote, wrongBoxButton, clearBoxButton);
  const imageTools = el("div", { class: "toolbar-group" },
    drawButton,
    // an image without boxes (or a project without them) has no use for the box buttons
    el("div", { class: "toolbar-group", hidden: !hasBoxes },
      button(t("image.nextBox"), () => goToBox(1)),
      button(t("image.prevBox"), () => goToBox(-1)),
      toggleBoxes,
      boxCount),
    adjustButton,
    doneButton,
    skipButton,
    boxTools);

  const drawTools = drawingToolbar(brushSize, {
    onTool: (tool) => drawing.chooseTool(tool),
    onSize: (size) => {
      brushSize = size;
      drawing.setBrushSize(size);
    },
    onUndo: () => drawing.undo(),
    onRedo: () => drawing.redo(),
    onCancel: () => drawing.cancel(),
    onFinish: () => drawing.finish(),
  });

  const panel = annotationsPanel({
    hasBoxes,
    actions: {
      select: (id) => (selectedAnnotationId() === id ? select(null) : select({ kind: "annotation", id }, { zoom: true })),
      edit: (id) => editDrawing(id),
      relabel: (id) => relabel(id),
      toggleHidden: (id) => {
        saved.setHidden(id, !saved.isHidden(id));
        updateControls();
      },
      remove: (id) => askDelete(id),
      link: (id) => askLink(id),
    },
  });

  root.replaceChildren(
    el("div", { class: "image-screen" },
      el("div", { class: "image-toolbar" },
        el("a", { class: "btn btn-quiet", href: hashFor.project(project) }, `← ${project}`),
        el("div", { class: "image-title" },
          el("strong", { class: "selectable" }, imageId),
          doneBadge),
        imageTools,
        drawTools.element),
      // The panels and the message are beside the stage, not in it: the stage refuses every touch
      // (`touch-action: none`), and the sliders and the list need theirs.
      el("div", { class: "image-main" }, stage, adjustments.panel, panel.element, message)));

  // --- the viewer, and what it draws over the picture

  const viewer = new Viewer(canvas);
  onLeave(() => viewer.destroy());
  viewer.setAdjustments(state.adjustments);      // before the picture, so that it is shown adjusted from the first frame
  viewer.setImage(bitmap, scale);
  viewer.setBoxes(state.boxes);

  const saved = new SavedLayer({
    scale,
    fetchMask: (annotation) => server.mask(annotation.annotation_id),
    onChange: () => viewer.requestRender(),
  });
  onLeave(() => saved.destroy());
  saved.setAnnotations(state.annotations);

  // --- the time spent on the image (sent as the screen is left, too)

  onLeave(startHeartbeat({
    send: (seconds) => server.heartbeat(seconds).catch((error) => {
      console.warn("The time spent on the image could not be sent.", error);
    }),
  }));

  // --- messages over the stage

  let messageTimer = null;
  onLeave(() => clearTimeout(messageTimer));

  /** Say something over the stage for a moment (and to a screen reader, which hears `role="status"`). */
  function say(text, ms = MESSAGE_MS) {
    if (signal.aborted) return;      // the screen was left: no message, and no timer, for a page that is gone
    message.textContent = text;
    message.hidden = false;
    clearTimeout(messageTimer);
    messageTimer = setTimeout(() => {
      message.hidden = true;
    }, ms);
  }

  // --- drawing (drawing-session.js), drawn over the saved annotations

  const drawing = startDrawingSession({
    viewer,
    width: bitmap.width,
    height: bitmap.height,
    displayScale: scale,
    draftKey: key,
    draftLookup,
    signal,
    onLeave,
    screen: { show: showSession, say, ask: (sheet) => showSheet(root, sheet) },
    onOpenPicker,
    onSelectAt,
    onSave,
    brushSize,
  });
  viewer.setOverlayRenderer((ctx, view) => {
    saved.render(ctx);
    drawing.render(ctx, view);
    drawSelectedBox(ctx, view);
  });

  // ------------------------------------------------------------------------- what the toolbar shows

  /**
   * The drawing session says what changed in it: the mode, the tool, undo and redo, whether a
   * drawing may begin or is being saved, and which saved annotation is being drawn again (that one
   * is left to the drawing layer, until its save is over).
   *
   * @param {import("./drawing-session.js").SessionState} session
   */
  function showSession(session) {
    state.session = session;
    saved.setEditing(session.mode !== "idle" || session.saving ? session.annotationId : null);
    drawTools.showTool(session.tool);
    drawTools.showHistory(session.canUndo, session.canRedo);
    updateControls();
  }

  /** Bring the buttons, the box tools and the panel up to date with the state. */
  function updateControls() {
    const session = state.session;
    const idle = session === null || session.mode === "idle";
    const quiet = !state.busy && !session?.saving;      // nothing of the screen's on its way to the server
    imageTools.hidden = !idle;
    drawTools.element.hidden = idle;
    drawButton.disabled = !session?.ready || state.busy;
    doneButton.disabled = !quiet || !state.boxes.every((box) => box.resolved);
    skipButton.disabled = !quiet;
    // (a done image sent back to the queue by a correction is neither "Concluída" nor out of the queue)
    doneBadge.hidden = state.status !== "done";
    skipButton.hidden = state.status === "done";
    boxCount.textContent = t("progress.boxes", {
      done: state.boxes.filter((box) => box.resolved).length,
      total: state.boxes.length,
    });

    const box = selectedBox();
    boxTools.hidden = box === null;
    if (box !== null) {
      const flagged = box.decision === "wrong_box";
      boxNote.textContent = flagged ? t("box.flagged", { box: box.box_id }) : t("box.selected", { box: box.box_id });
      wrongBoxButton.hidden = flagged;
      clearBoxButton.hidden = !flagged;
      wrongBoxButton.disabled = !quiet;
      clearBoxButton.disabled = !quiet;
    }

    panel.show({
      annotations: state.annotations,
      selectedId: selectedAnnotationId(),
      isHidden: (id) => saved.isHidden(id),
      busy: !idle || !quiet,
    });
  }

  // ------------------------------------------------------------------------- selecting

  function annotationById(id) {
    return state.annotations.find((annotation) => annotation.annotation_id === id) ?? null;
  }

  function selectedAnnotationId() {
    return state.selection?.kind === "annotation" ? state.selection.id : null;
  }

  function selectedBox() {
    if (state.selection?.kind !== "box") return null;
    return state.boxes.find((box) => box.box_id === state.selection.id) ?? null;
  }

  /** The number the panel shows for an annotation ("#2"). */
  function numberOf(id) {
    return numberAnnotations(state.annotations).find((row) => row.annotation.annotation_id === id)?.number ?? "?";
  }

  /**
   * Select an annotation, a box, or nothing (null). An annotation fades the others, and with `zoom`
   * the view goes to it; a box becomes the one "Next box" counts from, and shows its tools.
   */
  function select(selection, { zoom = false } = {}) {
    state.selection = selection;
    saved.select(selection?.kind === "annotation" ? selection.id : null);
    if (selection?.kind === "box") state.currentBox = state.boxes.findIndex((box) => box.box_id === selection.id);
    if (zoom && selection?.kind === "annotation") {
      const annotation = annotationById(selection.id);
      if (annotation !== null) viewer.zoomToRect(bboxToDisplay(annotation.bbox, scale), ZOOM_MARGIN);
    }
    viewer.requestRender();      // the band of the selected box
    updateControls();
  }

  /**
   * A tap of the Pencil in idle mode, at (x, y) of the display image: the annotation painted there
   * (the smallest, where they overlap); else a box there or with its outline near; else nothing.
   */
  function onSelectAt(x, y) {
    const id = saved.annotationAt(x, y);
    if (id !== null) {
      select({ kind: "annotation", id }, { zoom: true });
      return;
    }
    const slop = BOX_TAP_SLOP / viewer.view.scale;      // the same size on the screen at every zoom
    const boxId = hasBoxes && state.boxesVisible ? boxAt(state.boxes, x, y, scale, slop) : null;
    select(boxId === null ? null : { kind: "box", id: boxId });
  }

  /** Zoom to the next (1) or previous (-1) box that is not resolved yet, and select it. */
  function goToBox(direction) {
    const index = nextBoxIndex(state.boxes, state.currentBox, direction);
    if (index === -1) {
      say(t("image.allBoxesDone"));
      return;
    }
    select({ kind: "box", id: state.boxes[index].box_id });
    viewer.zoomToRect(boxToRect(state.boxes[index], scale), ZOOM_MARGIN);
    say(t("image.boxPosition", { n: index + 1, total: state.boxes.length }));
  }

  function setBoxesVisible(visible) {
    state.boxesVisible = visible;
    viewer.setBoxesVisible(visible);
    toggleBoxes.textContent = visible ? t("image.hideBoxes") : t("image.showBoxes");
  }

  /**
   * The selected box gets a light band under its dashed line (the viewer draws the boxes after this
   * overlay, so the line stays on top), a fixed number of screen pixels wide at every zoom.
   */
  function drawSelectedBox(ctx, view) {
    const box = selectedBox();
    if (box === null || !state.boxesVisible) return;
    const { x0, y0, x1, y1 } = boxToRect(box, scale);
    ctx.strokeStyle = SELECTED_BOX.color;
    ctx.lineWidth = SELECTED_BOX.width / view.scale;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  }

  // ------------------------------------------------------------------------- drawing, labelling, saving

  /** "Draw": the saved annotations are shown as they are (none faded) while drawing. */
  function startDrawing() {
    if (selectedAnnotationId() !== null) select(null);
    drawing.draw();
  }

  /**
   * "Finish" with something drawn: the label picker. When an annotation is drawn again, its label and
   * its unsure flag are chosen to begin with.
   *
   * @param {{annotationId: number | null, choose: (labelId: number, unsure: boolean) => void,
   *   cancel: () => void}} picker from the drawing session: the annotation (null: a new one), and
   *   the two ways out
   */
  function onOpenPicker(picker) {
    const drawnAgain = picker.annotationId === null ? null : annotationById(picker.annotationId);
    openLabelPicker({
      host: root,
      project,
      signal,
      current: drawnAgain === null ? null : { labelId: drawnAgain.label_id, unsure: drawnAgain.unsure },
      onChoose: picker.choose,
      onCancel: picker.cancel,
    });
  }

  /**
   * A label was chosen: send the drawing. A new annotation is a POST with its client id, brought up
   * to date with a PUT when an earlier upload of it may have been kept with other content
   * (retry.js `saveNew`); a drawing of a saved annotation is a PUT based on the version this screen
   * knows. Kept: the image's data is read again, and once the new mask is in, the drawing gives way
   * to it (`saved()`), so the annotation never blinks out. Refused, or not answered: the expert goes
   * back to the drawing (`failed()`, saying whether the server may have kept it all the same), which
   * keeps its draft, and the message says why; a version conflict reads the data again too, so that
   * saving again is based on the version that is there now.
   *
   * @param {{annotationId: number | null, labelId: number, unsure: boolean, clientUuid: string | null,
   *   activeSeconds: number, strokeCount: number, uncertain: object | null,
   *   exportCrop: () => Promise<object | null>, saved: () => void,
   *   failed: (outcome?: {maybeKept?: boolean}) => void}} save from the drawing session (its `onSave`)
   */
  async function onSave(save) {
    say(t("image.saving"));
    let annotation;
    try {
      const crop = await save.exportCrop();
      if (crop === null) throw new Error("nothing is drawn");      // "Finish" lets no empty drawing through
      const sent = { crop, labelId: save.labelId, unsure: save.unsure, activeSeconds: save.activeSeconds, strokeCount: save.strokeCount };
      if (save.annotationId === null) {
        annotation = await saveNew(server, { ...sent, clientUuid: save.clientUuid }, save.uncertain);
      } else {
        const before = annotationById(save.annotationId);
        if (before === null) {
          throw new ApiError(404, { error: "unknown_annotation", message: "the annotation is no longer on the image" });
        }
        annotation = await server.redraw(before, sent);
      }
    } catch (error) {
      if (signal.aborted) return;      // the screen was left: the draft is still there for next time
      save.failed({ maybeKept: mayHaveBeenKept(error) });
      say(t("image.saveFailed", { detail: errorText(error) }), PROBLEM_MS);
      if (isConflict(error)) refreshQuietly();
      return;
    }

    let problem = null;      // the image's data could not be read again: the panel is out of date
    let reopened = false;    // the drawing moved to another box of a done image (see `refresh`)
    try {
      reopened = await refresh();
      await saved.whenReady(annotation.annotation_id);
    } catch (error) {
      problem = error;
    }
    save.saved();      // the server has the drawing: it and its draft go, whatever happened since
    // "Saved" takes the place of what `refresh` said, so it carries that too.
    const said = reopened ? `${t("image.saved")} ${t("image.reopened")}` : t("image.saved");
    if (problem === null) say(said, reopened ? PROBLEM_MS : MESSAGE_MS);
    else say(`${said} ${errorText(problem)}`, PROBLEM_MS);
  }

  // ------------------------------------------------------------------------- the panel's actions

  /** "Edit drawing": the annotation's mask comes from the server, and the drawing session takes it. */
  function editDrawing(id) {
    const annotation = annotationById(id);
    if (annotation === null) return;
    busyWith(async () => {
      const mask = await createImageBitmap(await server.mask(id));
      try {
        if (!signal.aborted && drawing.edit(annotation, mask)) select(null);
      } finally {
        mask.close?.();
      }
    });
  }

  /** "Change label": the picker, then a PUT of the label and the flag only (nothing, if neither changed). */
  function relabel(id) {
    const annotation = annotationById(id);
    if (annotation === null) return;
    openLabelPicker({
      host: root,
      project,
      signal,
      title: t("picker.relabelTitle"),
      current: { labelId: annotation.label_id, unsure: annotation.unsure },
      onChoose: (labelId, unsure) => {
        if (labelId === annotation.label_id && unsure === annotation.unsure) return;      // no new version for nothing
        busyWith(async () => {
          await server.relabel(annotation, { labelId, unsure });
          await refresh();
        });
      },
      onCancel: () => {},
    });
  }

  /** "Delete", asked first. The deletion is soft: the server keeps the annotation in its history. */
  function askDelete(id) {
    const annotation = annotationById(id);
    if (annotation === null) return;
    showSheet(root, {
      title: t("panel.deleteQuestion", { n: numberOf(id) }),
      text: t("panel.deleteText"),
      actions: [
        { label: t("common.cancel"), primary: true, onClick: () => {} },
        {
          label: t("panel.delete"),
          onClick: () => busyWith(async () => {
            await server.remove(annotation);
            await refresh();
          }),
        },
      ],
    });
  }

  /** "Link box": the image's boxes to choose from, or none (the annotation becomes one the expert added). */
  function askLink(id) {
    const annotation = annotationById(id);
    if (annotation === null) return;
    const linkTo = (boxIds) => busyWith(async () => {
      await server.link(annotation, boxIds);
      await refresh();
    });
    showSheet(root, {
      title: t("panel.linkQuestion", { n: numberOf(id) }),
      text: annotation.linked_boxes.length > 0
        ? t("panel.linkedNow", { boxes: annotation.linked_boxes.join(", ") })
        : t("panel.linkedNone"),
      actions: [
        ...state.boxes.map((box) => ({ label: box.box_id, onClick: () => linkTo([box.box_id]) })),
        { label: t("panel.noBox"), onClick: () => linkTo([]) },
        { label: t("common.back"), primary: true, onClick: () => {} },
      ],
    });
  }

  // ------------------------------------------------------------------------- the boxes' verdicts

  /** "Wrong box": the reasons to choose from, then the verdict. */
  function askWrongBox() {
    const box = selectedBox();
    if (box === null) return;
    const flag = (reason) => () => decide(box, "wrong_box", reason);
    showSheet(root, {
      title: t("box.wrongQuestion"),
      text: box.box_id,
      actions: [
        { label: t("box.reasonHealthy"), onClick: flag("healthy") },
        { label: t("box.reasonRestoration"), onClick: flag("restoration") },
        { label: t("box.reasonArtefact"), onClick: flag("artefact") },
        { label: t("box.reasonOther"), onClick: flag("other") },
        { label: t("common.back"), onClick: () => {} },
      ],
    });
  }

  /**
   * Send a verdict on a box; the server answers with the state of every box of the image. Taking
   * back the "wrong box" of a done image sends the image back to the queue (the server does it with
   * the verdict), so a done image's data is read again, which says whether it is still done.
   */
  function decide(box, decision, reason) {
    if (box === null) return;
    busyWith(async () => {
      state.boxes = await server.decide(box.box_id, decision, reason);
      viewer.setBoxes(state.boxes);
      updateControls();
      if (state.status === "done") await refresh();
    });
  }

  // ------------------------------------------------------------------------- finishing the image

  /** "Image done". A 409 names the boxes still open (the screen's boxes were out of date): read again. */
  function finishImage() {
    busyWith(async () => {
      try {
        await server.done();
      } catch (error) {
        if (error?.status !== 409 || error.body?.error !== "unresolved_boxes") throw error;
        say(t("image.unresolvedBoxes", { boxes: (error.body.box_ids ?? []).join(", ") }), PROBLEM_MS);
        await refresh();
        return;
      }
      await openNext();
    });
  }

  /** "Skip": the image goes to the end of the queue. */
  function skipImage() {
    busyWith(async () => {
      await server.skip();
      await openNext();
    });
  }

  /** Open the next image of the queue, or the project screen when nothing is left. */
  async function openNext() {
    const queue = await server.queue();
    const next = nextImage(queue.next, imageId);
    navigate(next === null
      ? hashFor.project(project, { allDone: queue.next.length === 0 })
      : hashFor.image(project, next));
  }

  // ------------------------------------------------------------------------- the server's data

  /**
   * Read the image's data again and show it. If the image was done and is not any more, a change
   * of this screen's left one of its boxes unresolved and the server sent it back to the queue:
   * that is said, over the stage.
   *
   * @returns {Promise<boolean>} whether the image was sent back to the queue
   */
  async function refresh() {
    const reopened = apply(await server.details());
    if (reopened) say(t("image.reopened"), PROBLEM_MS);
    return reopened;
  }

  /** `refresh`, saying a failure instead of throwing it. */
  function refreshQuietly() {
    refresh().catch((error) => {
      if (!signal.aborted) say(errorText(error), PROBLEM_MS);
    });
  }

  /**
   * Show the image's data as the server gave it. A selection of something that is gone is dropped.
   *
   * @returns {boolean} whether the image was done and is not any more
   */
  function apply(details) {
    const reopened = state.status === "done" && details.status !== "done";
    state.status = details.status;
    state.boxes = details.boxes;
    state.annotations = details.annotations;
    viewer.setBoxes(state.boxes);
    saved.setAnnotations(state.annotations);
    const gone = state.selection !== null
      && (state.selection.kind === "annotation" ? annotationById(state.selection.id) === null : selectedBox() === null);
    if (gone) select(null);
    else updateControls();
    return reopened;
  }

  /**
   * Do one change with the server, the other buttons waiting meanwhile; a failure is said (and a
   * version conflict reads the data again).
   */
  async function busyWith(work) {
    if (state.busy) return;
    state.busy = true;
    updateControls();
    try {
      await work();
    } catch (error) {
      if (signal.aborted) return;
      say(errorText(error), PROBLEM_MS);
      if (isConflict(error)) refreshQuietly();
    } finally {
      if (!signal.aborted) {
        state.busy = false;
        updateControls();
      }
    }
  }
}

/** Whether the server refused a change because the annotation was changed elsewhere meanwhile. */
function isConflict(error) {
  return error?.status === 409 && error.body?.error === "version_conflict";
}
