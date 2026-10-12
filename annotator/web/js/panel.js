/**
 * panel.js: the list of the image's annotations, a panel at the right of the picture.
 *
 * Like the layers of a drawing app. Each row says, in a line:
 *
 *     #2 · ● Cárie · incerto · img_a_b00
 *
 * the annotation's number (ordering.js: #1, #2... in the order they were made, as the export
 * numbers them), its label's colour and name, "incerto" if it was saved as unsure, and the box it
 * is linked to, or "adicionada" when the project has boxes and the annotation is in none (the expert
 * saw something the boxes missed). A project without boxes says nothing there.
 *
 * Tapping a row selects the annotation (tapping it again lets it go): the image screen zooms to it
 * and fades the others. The selected row opens its actions: **Edit drawing**, **Change label**,
 * **Hide / Show**, **Delete** and, in a project with boxes, **Link box**. What they do is the image
 * screen's (`actions`); the panel only draws the list and says which button was tapped.
 *
 * The panel can be folded away to see the whole picture, with the button at its top; it stays as
 * it was left from one image to the next, while the page is open.
 *
 * The list is drawn again from the image screen's data each time it changes (`show`): an image has
 * a few annotations, and drawing them all again is simpler than keeping each row in step. The screen
 * calls `show` whenever anything on it changes (every stroke, in drawing mode), so a `show` with
 * nothing new for the panel draws nothing.
 */

import { t } from "./i18n.js";
import { numberAnnotations } from "./ordering.js";
import { el, swatch } from "./ui.js";

/** Whether the panel is open. It outlives the screen, so the next image opens the same way. */
let panelOpen = true;

/**
 * Where an annotation belongs, as the row says it: its boxes, "adicionada", or nothing.
 *
 * @param {{source: "box" | "expert_added" | null, linked_boxes: string[]}} annotation as the server lists it
 * @returns {string | null} null in a project without boxes
 */
export function linkText(annotation) {
  if (annotation.source === "box") return annotation.linked_boxes.join(", ");
  if (annotation.source === "expert_added") return t("panel.added");
  return null;
}

/**
 * Make the panel. It is empty until `show` is called.
 *
 * @param {object} options
 * @param {boolean} options.hasBoxes whether the image has boxes (then "Link box" is offered)
 * @param {object} options.actions what the taps do, each given the annotation's id
 * @param {(id: number) => void} options.actions.select a row was tapped
 * @param {(id: number) => void} options.actions.edit "Edit drawing"
 * @param {(id: number) => void} options.actions.relabel "Change label"
 * @param {(id: number) => void} options.actions.toggleHidden "Hide" / "Show"
 * @param {(id: number) => void} options.actions.remove "Delete"
 * @param {(id: number) => void} options.actions.link "Link box"
 * @returns {{element: HTMLElement, show: (view: {annotations: object[], selectedId: number | null,
 *   isHidden: (id: number) => boolean, busy: boolean}) => void}} the panel, and how to draw its
 *   list: `busy` makes every row and action unusable (while drawing, or while a change is on its way)
 */
export function annotationsPanel({ hasBoxes, actions }) {
  const list = el("ol", { class: "annotation-list" });
  const body = el("div", { class: "annotations-body", id: "annotations-body", hidden: !panelOpen }, list);
  const toggle = el("button", {
    class: "panel-toggle",
    type: "button",
    "aria-expanded": String(panelOpen),
    "aria-controls": body.id,
    onclick: () => {
      panelOpen = !panelOpen;
      body.hidden = !panelOpen;
      toggle.setAttribute("aria-expanded", String(panelOpen));
    },
  }, t("panel.title", { count: 0 }));
  const element = el("section", { class: "annotations-panel" }, toggle, body);
  let shown = null;      // what the list shows now, written as one text (see `show`)

  /** Draw the list again, unless it already shows exactly this. */
  function show({ annotations, selectedId, isHidden, busy }) {
    const now = JSON.stringify([annotations, selectedId, annotations.map((a) => isHidden(a.annotation_id)), busy]);
    if (now === shown) return;
    shown = now;
    toggle.textContent = t("panel.title", { count: annotations.length });
    if (annotations.length === 0) {
      list.replaceChildren(el("li", { class: "muted annotation-empty" }, t("panel.empty")));
      return;
    }
    list.replaceChildren(...numberAnnotations(annotations).map(({ number, annotation }) =>
      row(number, annotation, annotation.annotation_id === selectedId, isHidden(annotation.annotation_id), busy)));
  }

  /** One annotation: its line, and its actions when it is the selected one. */
  function row(number, annotation, selected, hidden, busy) {
    const id = annotation.annotation_id;
    const where = linkText(annotation);
    const button = (label, action) =>
      el("button", { class: "btn", type: "button", disabled: busy, onclick: () => action(id) }, label);
    return el("li", { class: selected ? "annotation-row selected" : "annotation-row" },
      el("button", {
        class: "row-main",
        type: "button",
        "aria-pressed": String(selected),
        disabled: busy,
        onclick: () => actions.select(id),
      },
      el("span", { class: "row-number" }, t("panel.number", { n: number })),
      swatch(annotation.color),
      el("span", { class: "row-label" }, annotation.label_name),
      annotation.unsure ? el("span", { class: "row-meta" }, t("panel.unsure")) : null,
      where === null ? null : el("span", { class: "row-meta" }, where),
      hidden ? el("span", { class: "row-meta tag" }, t("panel.hiddenTag")) : null),
      selected
        ? el("div", { class: "row-actions" },
          button(t("panel.edit"), actions.edit),
          button(t("panel.relabel"), actions.relabel),
          button(hidden ? t("panel.show") : t("panel.hide"), actions.toggleHidden),
          hasBoxes ? button(t("panel.link"), actions.link) : null,
          button(t("panel.delete"), actions.remove))
        : null);
  }

  return { element, show };
}
