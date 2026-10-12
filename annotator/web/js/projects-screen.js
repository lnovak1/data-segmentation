/**
 * projects-screen.js: the home screen. The projects with their progress, and the instructions.
 *
 * `GET /api/projects` lists every project of the server as one of two shapes:
 *
 *     {name, images_total, images_done, boxes_total, boxes_resolved}    a project that works
 *     {name, error}                                                      one that does not
 *
 * A project that works is a card that opens it, with a button under it for the project's labels
 * (the Etiquetas screen: each project has its own). One that does not is a grey card with the
 * message, which cannot be opened: the person who set up the server has to mend it, and the other
 * projects must stay usable meanwhile.
 */

import { api, apiPath } from "./api.js";
import { t } from "./i18n.js";
import { hashFor } from "./routes.js";
import { rememberedName } from "./storage.js";
import { el, progressBlock } from "./ui.js";

/** Whether the instructions are open. It outlives the screen: drawing it again must not close it. */
let instructionsOpen = true;

/** @param {import("./main.js").ScreenContext} context */
export async function projectsScreen({ root, signal }) {
  const projects = await api(apiPath("projects"), { signal });
  const name = rememberedName();

  root.replaceChildren(
    el("div", { class: "page" },
      el("header", { class: "page-header" },
        el("h1", {}, t("projects.title")),
        name ? el("p", { class: "muted" }, t("projects.hello", { name })) : null),
      projects.length > 0
        ? el("div", { class: "project-grid" }, projects.map(projectCard))
        : el("div", { class: "card" },
          el("p", {}, t("projects.empty")),
          el("p", { class: "muted small selectable" }, t("projects.emptyHint"))),
      instructionsPanel()));
}

/**
 * One project of the list: a card that opens it, or a grey one that says what is wrong. The card
 * is two links side by side in one frame, not a link with a link in it (which HTML does not allow):
 * the big one opens the project, the button under it its labels.
 */
function projectCard(project) {
  if (project.error !== undefined) {
    return el("div", { class: "card card-disabled", "aria-disabled": "true" },
      el("h2", {}, project.name),
      el("p", { class: "error" }, t("projects.unavailable")),
      el("p", { class: "muted small selectable" }, project.error));
  }
  return el("div", { class: "card project-card" },
    el("a", { class: "card-link", href: hashFor.project(project.name) },
      el("h2", {}, project.name),
      progressBlock(project)),
    el("div", { class: "card-footer" },
      el("a", { class: "btn", href: hashFor.labels(project.name) }, t("labels.title"))));
}

/**
 * The Instruções panel: how to annotate a lesion, the gestures, and the definition of the edge of
 * a lesion. It is a <details> element, which the browser opens and closes by itself.
 */
function instructionsPanel() {
  return el("details", {
    class: "panel",
    open: instructionsOpen,
    ontoggle: (event) => { instructionsOpen = event.target.open; },
  },
  el("summary", {}, t("instructions.title")),
  el("div", { class: "panel-body" },
    el("section", {},
      el("h3", {}, t("instructions.flowTitle")),
      el("ol", { class: "steps" },
        el("li", {}, t("instructions.step1")),
        el("li", {}, t("instructions.step2")),
        el("li", {}, t("instructions.step3")),
        el("li", {}, t("instructions.step4")),
        el("li", {}, t("instructions.step5")))),
    el("section", {},
      el("h3", {}, t("instructions.gesturesTitle")),
      el("ul", { class: "gestures" },
        el("li", {}, t("instructions.pan")),
        el("li", {}, t("instructions.zoom")),
        el("li", {}, t("instructions.undo")),
        el("li", {}, t("instructions.pencil")))),
    el("section", { class: "boundary" },
      el("h3", {}, t("instructions.boundaryTitle")),
      el("p", {}, t("instructions.boundary")))));
}
