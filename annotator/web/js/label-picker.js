/**
 * label-picker.js: choosing the label of an annotation, in a sheet at the bottom of the screen.
 *
 * It opens when the expert taps "Finish" with something drawn (drawing-session.js "open-picker"),
 * and from the annotations panel's "Change label". In it:
 *
 *  - **the project's labels**, as large chips with their colour, the one used most recently first
 *    (`GET /api/projects/{p}/labels` gives them in that order). A tap chooses one;
 *  - **"+ New label"**, a text field. The expert types a name, or writes it with the Pencil
 *    (Scribble turns handwriting in a text field into text by itself), and taps "Create" (or the
 *    keyboard's return key). `POST /api/projects/{p}/labels {name}` makes it, and the server is
 *    careful that the list does not drift into "caries", "Caries" and "cárie":
 *      - the same name, however it is written, is **409 `exists`** with that label: it is chosen;
 *      - a name very close to one that exists ("caries" beside "Cárie") is **409 `near_match`**
 *        with the close ones: the sheet asks "Did you mean “Cárie”?", with "Use existing" (the
 *        closest one is chosen) and "Create anyway" (the same request with `force: true`);
 *  - **"Unsure"**, a switch that marks the annotation as low-confidence;
 *  - **"Back"**, which closes the sheet and goes back to the drawing, and **"Save"**, which closes
 *    it and hands over the choice: `onChoose(labelId, unsure)`. The saving itself is the caller's.
 *
 * What was done last is the choice: a tap on a chip empties the field, and typing in the field
 * lets go of the chip. So "Save" with a name typed in the field makes that label first (as
 * "Create" would) and then saves with it, which is what someone who wrote a name and tapped "Save"
 * means.
 *
 * When an annotation is drawn again or relabelled, its label and its "Unsure" are chosen to begin
 * with (`current`).
 *
 * Every name and colour comes from the server and goes on the page through `el` (ui.js), as text:
 * a label called `<img onerror=...>` is shown as those characters.
 */

import { api, apiPath } from "./api.js";
import { errorText } from "./errors.js";
import { t } from "./i18n.js";
import { withLabelFirst } from "./ordering.js";
import { el, sheetFrame, swatch } from "./ui.js";

/** The longest label name the server takes (annotator/annotator/domain/labels.py MAX_NAME_LENGTH). */
const MAX_NAME_LENGTH = 40;

/**
 * Open the label picker.
 *
 * @param {object} options
 * @param {HTMLElement} options.host where the sheet goes: the screen's root
 * @param {string} options.project the project whose labels these are
 * @param {AbortSignal} options.signal the screen's: its requests stop when it is left
 * @param {{labelId: number, unsure: boolean} | null} [options.current] what is chosen to begin
 *   with: the annotation's own label and flag, when it has them
 * @param {string} [options.title] the sheet's title (default "Label")
 * @param {(labelId: number, unsure: boolean) => void} options.onChoose "Save": the sheet is closed
 * @param {() => void} options.onCancel "Back": the sheet is closed
 * @returns {() => void} closes the sheet without an answer (neither function is called)
 */
export function openLabelPicker({ host, project, signal, current = null, title = t("picker.title"), onChoose, onCancel }) {
  const labelsPath = apiPath("projects", project, "labels");
  const state = {
    labels: null,                          // null until the list has come
    chosen: current?.labelId ?? null,      // the chosen label's id
    unsure: current?.unsure === true,
    question: null,                        // the near-match question: {candidate, name}, or null
    busy: false,                           // a label is being made
    closed: false,
  };

  // --- the pieces of the sheet

  const chips = el("div", { class: "chips", role: "group", "aria-label": t("picker.labels") },
    el("p", { class: "muted" }, t("common.loading")));

  const field = el("input", {
    type: "text",
    class: "picker-field",
    placeholder: t("picker.newLabel"),
    "aria-label": t("picker.newLabel"),
    autocapitalize: "sentences",
    autocomplete: "off",
    autocorrect: "off",          // the iPad must not "correct" a clinical term into another word
    spellcheck: "false",
    enterkeyhint: "done",
    maxlength: MAX_NAME_LENGTH,
    oninput: () => {
      if (field.value.trim() !== "") state.chosen = null;      // what was done last is the choice
      state.question = null;
      problem.hidden = true;
      update();
    },
  });
  const createButton = el("button", { class: "btn", type: "submit" }, t("picker.create"));
  const newLabel = el("form", {
    class: "picker-new",
    novalidate: true,
    onsubmit: (event) => {
      event.preventDefault();                      // the form is sent by this code, not by the browser
      createLabel(field.value);
    },
  }, field, createButton);

  const questionText = el("p", {});
  const question = el("div", { class: "near-match", role: "alert", hidden: true },
    questionText,
    el("div", { class: "actions" },
      el("button", { class: "btn", type: "button", onclick: () => choose(state.question.candidate, true) },
        t("picker.useExisting")),
      el("button", { class: "btn", type: "button", onclick: () => createLabel(state.question.name, true) },
        t("picker.createAnyway"))));

  const problem = el("p", { class: "error", role: "alert", hidden: true });

  const unsureButton = el("button", {
    class: "btn",
    type: "button",
    "aria-pressed": String(state.unsure),
    onclick: () => {
      state.unsure = !state.unsure;
      update();
    },
  }, t("picker.unsure"));
  const saveButton = el("button", { class: "btn btn-primary", type: "button", onclick: save }, t("picker.save"));

  const { sheet, close: removeSheet } = sheetFrame(host, { title, className: "picker" },
    chips,
    newLabel,
    question,
    problem,
    el("div", { class: "picker-footer" },
      unsureButton,
      el("div", { class: "actions" },
        el("button", { class: "btn", type: "button", onclick: () => finish(onCancel) }, t("common.back")),
        saveButton)));
  sheet.focus();      // the dialog itself, not the field: the iPad's keyboard opens only when asked
  update();

  // --- the project's labels

  api(labelsPath, { signal }).then(
    (labels) => {
      // A label made while the list was on its way may not be in it: it stays in front.
      const made = (state.labels ?? []).filter((label) => !labels.some((other) => other.label_id === label.label_id));
      state.labels = [...made, ...labels];
      showChips();
    },
    (error) => {
      if (signal.aborted || state.closed) return;
      state.labels = [];
      showChips();
      showProblem(errorText(error));
    },
  );

  return close;

  // --- what the buttons do

  /**
   * Choose a label. One that was just made or found by its name goes to the front of the chips,
   * where the expert sees it chosen; a chip that is tapped stays where it is.
   */
  function choose(label, toFront = false) {
    if (toFront) state.labels = withLabelFirst(state.labels ?? [], label);
    state.chosen = label.label_id;
    state.question = null;
    field.value = "";
    problem.hidden = true;
    showChips();
  }

  /**
   * Make a label from a typed name, and choose it; or choose the one that has that name; or ask
   * about the close ones. `force` makes it even though it is close to one that exists.
   *
   * @returns {Promise<boolean>} whether a label is chosen afterwards
   */
  async function createLabel(text, force = false) {
    const name = text.trim();
    if (name === "" || state.busy) return false;
    state.busy = true;
    problem.hidden = true;
    update();
    try {
      const label = await api(labelsPath, { method: "POST", json: force ? { name, force } : { name }, signal });
      if (state.closed) return false;
      choose(label, true);
      return true;
    } catch (error) {
      if (signal.aborted || state.closed) return false;
      const code = error?.status === 409 ? error.body?.error : null;
      if (code === "exists" && error.body.label) {
        choose(error.body.label, true);        // the name is a label already: that one
        return true;
      }
      if (code === "near_match" && error.body.candidates?.length > 0) {
        state.question = { candidate: error.body.candidates[0], name };      // the closest one first
        return false;
      }
      showProblem(errorText(error));
      return false;
    } finally {
      state.busy = false;
      if (!state.closed) update();
    }
  }

  /** "Save": with the label chosen, or with the one the typed name makes. */
  async function save() {
    if (field.value.trim() !== "" && !(await createLabel(field.value))) return;
    if (state.chosen === null || state.closed) return;
    const { chosen, unsure } = state;
    finish(() => onChoose(chosen, unsure));
  }

  /** Close the sheet, then give the answer. */
  function finish(answer) {
    if (state.closed) return;
    close();
    answer();
  }

  function close() {
    state.closed = true;
    removeSheet();
  }

  // --- showing it

  function showProblem(text) {
    problem.textContent = text;
    problem.hidden = false;
  }

  /** Draw the chips again (the list, or which one is chosen, changed). */
  function showChips() {
    if (state.labels === null) return;
    chips.replaceChildren(...(state.labels.length === 0
      ? [el("p", { class: "muted" }, t("picker.empty"))]
      : state.labels.map((label) =>
        el("button", {
          class: "chip",
          type: "button",
          "data-label-id": label.label_id,
          "aria-pressed": "false",
          onclick: () => choose(label),
        }, swatch(label.color), el("span", {}, label.name)))));
    update();
  }

  /** Bring the chips, the buttons and the question up to date with the state. */
  function update() {
    const typed = field.value.trim() !== "";
    createButton.disabled = state.busy || !typed;
    saveButton.disabled = state.busy || (state.chosen === null && !typed);
    unsureButton.setAttribute("aria-pressed", String(state.unsure));
    question.hidden = state.question === null;
    if (state.question !== null) questionText.textContent = t("picker.didYouMean", { name: state.question.candidate.name });
    for (const chip of chips.querySelectorAll(".chip")) {
      chip.setAttribute("aria-pressed", String(Number(chip.dataset.labelId) === state.chosen));
      chip.disabled = state.busy;
    }
  }
}
