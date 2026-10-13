/**
 * project.js: one project, for the admin. Its settings, and what can be done to it.
 *
 *     GET    /api/admin/projects              [summary]   (the project is found in the list by its name)
 *     PATCH  /api/admin/projects/{p}          {queue_order?, archived?} -> the summary
 *     POST   /api/admin/projects/{p}/refresh  {} -> {added, missing, requeued, problems}
 *     POST   /api/admin/projects/{p}/exports  {include_unfinished} -> {file, images, annotations, bytes}
 *     GET    /api/admin/projects/{p}/exports  [{file, created_at, bytes}], newest first
 *     DELETE /api/admin/projects/{p}          {} -> the project as it was
 *
 * (Every write sends a JSON body, `{}` when it has nothing to say: the admin's server refuses any other. See api.js.)
 *
 * The screen is a column of cards, one for each thing that can be done:
 *
 *  - **The facts**: where the project's files are (the paths are relative to the data folder), how far it has got, the
 *    annotations, the images whose file has gone, the last activity.
 *  - **The queue order** (the settings): the groups of the queue file, first to work on first, moved with the up and
 *    down buttons (`orderEditor`, which the new-project form uses too). Save sends the order, and the server works every
 *    image's place in the queue out again at once, so the expert's queue follows. It needs a queue file: a project
 *    without one has no order to change.
 *  - **Refresh**: look at the images folder and the queue file again. New pictures are registered, pictures whose file
 *    has gone are flagged (they stay, with their work, in case the file comes back), the queue is worked out again.
 *    The answer says how many of each, and which files were skipped and why. Those sentences are the server's, in
 *    English, and are shown as they are under a heading in the admin's language.
 *  - **Export**: writes the project's annotations as one COCO file, for the training study to read (spec 8.1). The
 *    checkbox "include unfinished images" says which images: the ones that are done (the default, and what the
 *    training uses) or every image, each with its status. A line under it says how many that is, from the summary on
 *    the screen. The list below is the project's earlier exports, newest first, each with its date, its size and a link
 *    that downloads it. An export is a picture of one moment, so it can be made while the expert works, and it is a new
 *    file every time: nothing overwrites an earlier one, and the program never deletes any. The card on the list
 *    (projects.js) makes the default export in one tap; the choice of the checkbox is here.
 *  - **Archive / Unarchive**: an archived project is hidden from the expert and loses nothing.
 *  - **Delete**: only while the project has no annotation and no decision on a box (`projectActions` has "delete" for
 *    it); the button is not even shown otherwise, and the card says why. Asked first, in a sheet. The server checks
 *    again under the project's lock (409 `in_use`), because the summary may be a few minutes old.
 *
 * Refresh, Archive and Delete are also on each project's card of the list (projects.js). They are one piece of code,
 * actions.js, which both screens use: what a button sends, how it waits and what it does when the server says no are
 * written there; this screen says only where the answer goes (a card, and the line at the top).
 *
 * Whatever is done, the screen shows what the server answered: the summary that comes back replaces the one it had.
 * A failure is a red line at the top, in the admin's words (`adminErrorText`).
 *
 * **For a change that adds to this screen:** a card is a function that returns an element, and `draw` lists them. Add
 * the function and its place in `draw`. (The export's card, `exportCard`, is one.) The backups are not here: they belong
 * to the whole database and not to a project, and their card is under the list of projects (projects.js).
 *
 * This module also exports `orderEditor`, which new-project.js uses.
 */

import { ApiError, api, apiPath, isUnauthorized } from "../api.js";
import { formatDateTime, t } from "../i18n.js";
import { navigate } from "../routes.js";
import { el, pageHeader, progressBlock } from "../ui.js";
import {
  archiveNotice,
  archiveProject,
  confirmDelete,
  deleteProject,
  downloadLink,
  exportNotice,
  exportProject,
  listExports,
  noticeLine,
  refreshProject,
  refreshResult,
  runAction,
} from "./actions.js";
import { adminErrorText, adminHashFor, formatBytes, moveItem, projectActions } from "./logic.js";
import { factsList } from "./projects.js";

/**
 * The projects whose export card has "include unfinished images" ticked. It lives outside the screen, as the
 * new-project form's draft does, because changing the language draws the screen again, and a box ticked a moment ago
 * should not be found empty.
 */
const unfinishedTicked = new Set();

/** @param {{root: HTMLElement, params: Record<string, string>, signal: AbortSignal}} context */
export async function projectScreen({ root, params, signal }) {
  const name = params.name;
  const projectPath = apiPath("admin", "projects", name);

  /** The project as the server last said it (a summary). */
  let project = await loadProject();
  /** The queue order being edited: the project's, until the admin moves a group. */
  let order = [...project.queue_order];
  /** What the last Refresh said, to show in its card (actions.js: `{done: answer}`, or `{failed, lines}`). */
  let refreshed = null;
  /** The checkbox of the export card: every image, or only the ones that are done. It outlives the card's redraws. */
  let includeUnfinished = unfinishedTicked.has(name);
  /** The project's earlier exports, newest first, as the server last said it; `exportsProblem` is why it could not. */
  let earlier = [];
  let exportsProblem = null;

  await loadExports();

  const notice = noticeLine();
  const cards = el("div", {});
  root.replaceChildren(
    el("div", { class: "page" },
      pageHeader({ title: name, backHref: adminHashFor.projects(), backLabel: t("admin.project.back") }),
      notice.element,
      cards));
  draw();

  /** The summary of this project, from the list. A name that is not in the list is "no such project". */
  async function loadProject() {
    const listed = await api(apiPath("admin", "projects"), { signal });
    const found = listed.find((summary) => summary.name === name);
    if (found === undefined) {
      throw new ApiError(404, { error: "unknown_project", message: `there is no project named '${name}'` });
    }
    return found;
  }

  /** Read the project again, and draw the cards. */
  async function reload() {
    project = await loadProject();
    draw();
  }

  /** All the cards, drawn again from what the screen knows. */
  function draw() {
    cards.replaceChildren(factsCard(), queueCard(), refreshCard(), exportCard(), archiveCard(), deleteCard());
  }

  /**
   * Do what a button is for (actions.js): a failure is told in the line at the top, and after a refusal the project is
   * read again, since what the screen shows was out of date.
   */
  function act(button, work, busyText) {
    return runAction(button, work, { signal, notice, busyText, reload });
  }

  // ----------------------------------------------------------------------- the facts

  function factsCard() {
    const file = (value) => (value === null ? t("admin.project.none") : value);
    return el("section", { class: "card" },
      project.archived ? el("p", { class: "notice" }, t("admin.project.isArchived")) : null,
      progressBlock(project),
      factsList(project),
      el("dl", { class: "facts facts-files" },
        el("dt", {}, t("admin.project.imagesDir")), el("dd", { class: "selectable" }, project.images_dir),
        el("dt", {}, t("admin.project.boxesFile")), el("dd", { class: "selectable" }, file(project.boxes_file)),
        el("dt", {}, t("admin.project.queueFile")), el("dd", { class: "selectable" }, file(project.queue_file)),
        el("dt", {}, t("admin.project.createdAt")), el("dd", {}, formatDateTime(project.created_at))));
  }

  // ----------------------------------------------------------------------- the queue order

  function queueCard() {
    const title = el("h2", {}, t("admin.order.title"));
    if (project.queue_file === null) {
      return el("section", { class: "card section" }, title, el("p", { class: "muted" }, t("admin.project.noQueueFile")));
    }
    if (order.length === 0 && project.groups.length === 0) {
      return el("section", { class: "card section" }, title, el("p", { class: "muted" }, t("admin.project.noGroups")));
    }

    const unchanged = () => JSON.stringify(order) === JSON.stringify(project.queue_order);
    const save = el("button", { class: "btn btn-primary", type: "button", disabled: unchanged() },
      t("admin.project.saveOrder"));
    const discard = el("button", { class: "btn", type: "button", disabled: unchanged() },
      t("admin.project.discardOrder"));
    save.addEventListener("click", () => act(save, async () => {
      project = await api(projectPath, { method: "PATCH", json: { queue_order: order }, signal });
      order = [...project.queue_order];
      notice.say(t("admin.project.orderSaved"));
      draw();
    }));
    discard.addEventListener("click", () => {
      order = [...project.queue_order];
      draw();
    });

    const unused = project.groups.filter((group) => !project.queue_order.includes(group));
    return el("section", { class: "card section" },
      title,
      el("p", { class: "muted" }, t("admin.order.help")),
      orderEditor({
        order,
        onChange: (next) => {
          order = next;
          save.disabled = discard.disabled = unchanged();
        },
      }),
      unused.length > 0
        ? el("p", { class: "muted small selectable" }, t("admin.project.unusedGroups", { groups: unused.join(", ") }))
        : null,
      el("div", { class: "actions" }, save, discard));
  }

  // ----------------------------------------------------------------------- refresh

  function refreshCard() {
    const button = el("button", { class: "btn btn-primary", type: "button" }, t("admin.project.refresh"));
    button.addEventListener("click", () => act(button, async () => {
      refreshed = await refreshProject(name, { signal });
      project = await loadProject();
      if (unchangedOrder()) order = [...project.queue_order];       // the groups of the file may be others now
      draw();
    }, t("admin.project.refreshing")));

    return el("section", { class: "card section" },
      el("h2", {}, t("admin.project.refreshTitle")),
      el("p", { class: "muted" }, t("admin.project.refreshHelp")),
      refreshed ? refreshResult(refreshed) : null,
      el("div", { class: "actions" }, button));
  }

  /** Whether the order on the screen is the one the project has: nobody is half way through changing it. */
  function unchangedOrder() {
    return JSON.stringify(order) === JSON.stringify(project.queue_order);
  }

  // ----------------------------------------------------------------------- export

  /**
   * Read the project's earlier exports again. A list that cannot be read (the exports folder is not readable, say) does
   * not stop the screen: its card says why, and the rest of the screen works. A lost session or a left screen is not
   * that, and goes up as it always does (main.js knows what to do with each).
   */
  async function loadExports() {
    try {
      earlier = await listExports(name, { signal });
      exportsProblem = null;
    } catch (error) {
      if (signal.aborted || error?.name === "AbortError" || isUnauthorized(error)) throw error;
      earlier = [];
      exportsProblem = adminErrorText(error);
    }
  }

  /** The line under the checkbox: how many images the export will have, for the scope that is ticked. */
  function exportScope() {
    return includeUnfinished
      ? t("admin.export.scopeAll", { total: project.images_total })
      : t("admin.export.scopeFinished", { done: project.images_done, total: project.images_total });
  }

  function exportCard() {
    const scope = el("p", { class: "muted small" }, exportScope());
    const checkbox = el("input", { type: "checkbox", name: "include_unfinished", checked: includeUnfinished });
    checkbox.addEventListener("change", () => {
      includeUnfinished = checkbox.checked;
      if (includeUnfinished) unfinishedTicked.add(name);
      else unfinishedTicked.delete(name);
      scope.textContent = exportScope();
    });
    const button = el("button", { class: "btn btn-primary", type: "button" }, t("admin.export.button"));
    button.addEventListener("click", () => act(button, async () => {
      const result = await exportProject(name, { includeUnfinished, signal });
      await loadExports();                                  // the new file is the first of the list
      notice.say(exportNotice(result));
      draw();
    }, t("admin.export.exporting")));

    return el("section", { class: "card section" },
      el("h2", {}, t("admin.export.title")),
      el("p", { class: "muted" }, t("admin.export.help")),
      el("label", { class: "check" }, checkbox, el("span", {}, t("admin.export.includeUnfinished"))),
      scope,
      el("div", { class: "actions" }, button),
      el("h3", { class: "export-earlier" }, t("admin.export.earlier")),
      exportsProblem ? el("p", { class: "error", role: "alert" }, exportsProblem) : null,
      earlier.length > 0
        ? el("ul", { class: "export-list" }, earlier.map(exportRow))
        : el("p", { class: "muted" }, t("admin.export.none")));
  }

  /** One earlier export: its name, when and how big, and the link that downloads it. */
  function exportRow(item) {
    return el("li", { class: "export-row" },
      el("span", { class: "export-name selectable" }, item.file),
      el("span", { class: "export-meta muted" }, `${formatDateTime(item.created_at)} · ${formatBytes(item.bytes)}`),
      downloadLink(name, item.file));
  }

  // ----------------------------------------------------------------------- archive

  function archiveCard() {
    const archived = project.archived;
    const button = el("button", { class: "btn", type: "button" },
      archived ? t("admin.project.unarchive") : t("admin.project.archive"));
    button.addEventListener("click", () => act(button, async () => {
      project = await archiveProject(name, !archived, { signal });
      notice.say(archiveNotice(project));
      draw();
    }));
    return el("section", { class: "card section" },
      el("h2", {}, t("admin.project.archiveTitle")),
      el("p", { class: "muted" }, t("admin.project.archiveHelp")),
      el("div", { class: "actions" }, button));
  }

  // ----------------------------------------------------------------------- delete

  function deleteCard() {
    const title = el("h2", {}, t("admin.project.deleteTitle"));
    if (!projectActions(project).includes("delete")) {
      return el("section", { class: "card section" }, title, el("p", { class: "muted" }, t("admin.project.deleteBlocked")));
    }
    const button = el("button", { class: "btn btn-danger", type: "button" }, t("admin.project.delete"));
    button.addEventListener("click", () => confirmDelete(root, name, () => act(button, remove)));
    return el("section", { class: "card section" },
      title,
      el("p", { class: "muted" }, t("admin.project.deleteHelp")),
      el("div", { class: "actions" }, button));
  }

  /** DELETE; the project is gone, so the admin goes back to the list. A project with work in it is refused (409). */
  async function remove() {
    await deleteProject(name, { signal });
    navigate(adminHashFor.projects());
  }
}

/**
 * The queue order as a list, each group with an up button and a down button.
 *
 * The list changes itself when a button is pressed, and says so with `onChange(newOrder)`; the screen that made it
 * keeps the order. Having it here makes the list the same in the settings of a project and in the new-project
 * form. A button that would move a group past an end is out of use, and the keyboard's focus follows the group that
 * was moved, so that a group can be taken up or down several places by pressing the same button.
 *
 * @param {object} options
 * @param {string[]} options.order the groups, first to work on first
 * @param {Record<string, number>} [options.counts] how many images the queue puts in each group, when that is known
 *   (it is, right after a check). They are the counts of *this* order, so they are dropped as soon as a group moves
 * @param {(order: string[]) => void} options.onChange
 * @returns {HTMLElement}
 */
export function orderEditor({ order, counts = {}, onChange }) {
  const list = el("ol", { class: "order-list" });
  let current = [...order];
  let shown = counts;
  draw();
  return list;

  /** @param {{index: number, direction: "up" | "down"} | null} [focus] the button to give the keyboard's focus */
  function draw(focus = null) {
    list.replaceChildren(...current.map((group, index) => row(group, index)));
    if (focus === null) return;
    const other = focus.direction === "up" ? "down" : "up";
    for (const direction of [focus.direction, other]) {         // the same button, or else the one that still works
      const button = list.querySelector(`[data-index="${focus.index}"] [data-move="${direction}"]:not(:disabled)`);
      if (button) return button.focus();
    }
  }

  function row(group, index) {
    const count = Object.hasOwn(shown, group) ? shown[group] : undefined;      // a group may be called "constructor"
    return el("li", { class: "order-row", "data-index": index },
      el("span", { class: "order-position", "aria-hidden": "true" }, String(index + 1)),
      el("span", { class: "order-name selectable" }, group),
      count === undefined ? null : el("span", { class: "muted order-count" }, t("admin.order.images", { count })),
      mover("up", "▲", t("admin.order.up", { name: group }), index > 0, () => move(index, -1)),
      mover("down", "▼", t("admin.order.down", { name: group }), index < current.length - 1, () => move(index, 1)));
  }

  function mover(direction, arrow, label, allowed, onclick) {
    return el("button", {
      class: "btn btn-icon", type: "button", "data-move": direction, "aria-label": label, title: label,
      disabled: !allowed, onclick,
    }, arrow);
  }

  function move(index, delta) {
    current = moveItem(current, index, delta);
    shown = {};
    onChange([...current]);
    draw({ index: index + delta, direction: delta < 0 ? "up" : "down" });
  }
}
