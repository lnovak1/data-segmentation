/**
 * projects.js: the home screen of the admin page. Every project with its numbers and its buttons, and the way to make a
 * new one.
 *
 * `GET /api/admin/projects` lists every project, archived ones included, each as a *summary*:
 *
 *     {name, archived, created_at, images_dir, boxes_file, queue_file, queue_order, groups,
 *      images_total, images_done, images_missing, boxes_total, boxes_resolved, annotations,
 *      last_activity, can_delete}
 *
 * A project is a card: its name (and a mark if it is archived), how far it has got (the bar of the iPad's page,
 * `progressBlock`: images done and boxes resolved), the number of annotations, the images whose file has gone (only
 * when there are some: it is a warning, and a card without one is quiet) and when anyone last worked on it. Under
 * them are its buttons, which are what `projectActions` (logic.js) says for that summary, in its order:
 *
 *  - **Settings** opens the project's own screen (project.js), where the order of its queue is changed;
 *  - **Refresh** looks at the project's folder and queue file again, and says what it found in a sheet;
 *  - **Export** writes the project's COCO file, with the default scope (the images that are done), and says what it
 *    made in a sheet, with the link that downloads it;
 *  - **Archive** / **Unarchive** hides the project from the expert or brings it back;
 *  - **Delete** (only for a project that may be deleted: none has work in it) asks first, in a sheet.
 *
 * What Refresh, Archive and Delete do is not written here. They are the same on the project's own screen, and are
 * written once, in actions.js, as is the export's request; this screen only says where the answer goes: a line at the
 * top for what was done or went wrong, a sheet for what a refresh found or an export made, and a list that is read
 * again from the server after the actions that change what it shows, so that it always shows what is, counts and
 * buttons included.
 *
 * **Why Export runs the export, instead of opening the project's export panel.** It could have been a link, like
 * Settings. But Settings is the one button that goes elsewhere, because it opens a form; every button that *does*
 * something does it on the card, and tells the result in a sheet, as Refresh does, so an Export that only opened
 * another screen would be the odd one out, and one more tap away from what the admin asked for. The default export is
 * the usual one, too: the training reads only the images that are done (spec 10), and that is the scope of this
 * button. The choice that does need thought, "include unfinished images", is on the project's own screen (project.js),
 * beside the list of the earlier exports, and the sheet says so. A tap that makes a file by mistake costs nothing:
 * every export is a file of its own, which nothing overwrites.
 *
 * The button at the top, New project, opens the form (new-project.js).
 */

import { api, apiPath } from "../api.js";
import { formatDateTime, t } from "../i18n.js";
import { el, progressBlock } from "../ui.js";
import {
  archiveNotice,
  archiveProject,
  confirmDelete,
  deleteProject,
  exportProject,
  noticeLine,
  refreshProject,
  runAction,
  showExportOutcome,
  showRefreshOutcome,
} from "./actions.js";
import { adminHashFor, projectActions } from "./logic.js";

/** @param {{root: HTMLElement, signal: AbortSignal}} context */
export async function projectsScreen({ root, signal }) {
  /** The projects as the server last said it. */
  let projects = await api(apiPath("admin", "projects"), { signal });

  const notice = noticeLine();
  const grid = el("div", {});
  root.replaceChildren(
    el("div", { class: "page" },
      el("header", { class: "page-header" },
        el("h1", {}, t("admin.projects.title")),
        el("a", { class: "btn btn-primary header-action", href: adminHashFor.new() }, t("admin.projects.new"))),
      notice.element,
      grid));

  /** The list, drawn again from what the screen knows. */
  function draw() {
    grid.replaceChildren(projects.length > 0
      ? el("div", { class: "project-grid" }, projects.map(projectCard))
      : el("div", { class: "card" },
        el("p", {}, t("admin.projects.empty")),
        el("p", { class: "muted" }, t("admin.projects.emptyHint"))));
  }

  /** Read the list again, and draw it. */
  async function reload() {
    projects = await api(apiPath("admin", "projects"), { signal });
    draw();
  }

  /**
   * Do what a button is for (actions.js): a failure is told in the line at the top, and after a refusal the list is read
   * again, since it was out of date.
   */
  function run(button, work, busyText) {
    return runAction(button, work, { signal, notice, busyText, reload });
  }

  // ----------------------------------------------------------------------- a project's card

  /** One project of the list. */
  function projectCard(project) {
    return el("div", { class: project.archived ? "card admin-card card-archived" : "card admin-card" },
      el("div", { class: "admin-card-head" },
        el("h2", {}, project.name),
        project.archived ? el("span", { class: "badge badge-muted" }, t("admin.facts.archived")) : null),
      progressBlock(project),
      factsList(project),
      el("div", { class: "actions card-actions" }, projectActions(project).map((action) => BUTTONS[action](project))));
  }

  /**
   * A button of a card. Every card has the same four words, so a screen reader is told which project each one is for
   * ("Refresh: dev"). `onClick` is given the button, to put out of use while its work goes on.
   */
  function button(project, text, onClick, className = "btn") {
    const element = el("button", {
      class: className,
      type: "button",
      "aria-label": t("admin.projects.actionOn", { action: text, name: project.name }),
    }, text);
    element.addEventListener("click", () => onClick(element));
    return element;
  }

  /** Archive or unarchive: the same request with the opposite answer, and the same line to say which it was. */
  function archiveButton(project, text) {
    return button(project, text, (self) => run(self, async () => {
      const summary = await archiveProject(project.name, !project.archived, { signal });
      await reload();
      notice.say(archiveNotice(summary));
    }));
  }

  /** What each name of `projectActions` is: the button that does it. */
  const BUTTONS = {
    settings: (project) => el("a", {
      class: "btn",
      href: adminHashFor.project(project.name),
      "aria-label": t("admin.projects.actionOn", { action: t("admin.projects.settings"), name: project.name }),
    }, t("admin.projects.settings")),

    refresh: (project) => button(project, t("admin.projects.refresh"), (self) => run(self, async () => {
      const outcome = await refreshProject(project.name, { signal });
      await reload();                                       // its counts are not what they were
      showRefreshOutcome(root, project.name, outcome);
    }, t("admin.project.refreshing"))),

    export: (project) => button(project, t("admin.projects.export"), (self) => run(self, async () => {
      const result = await exportProject(project.name, { signal });
      showExportOutcome(root, project.name, result, { note: t("admin.export.finishedOnly") });
    }, t("admin.export.exporting"))),

    archive: (project) => archiveButton(project, t("admin.projects.archive")),
    unarchive: (project) => archiveButton(project, t("admin.projects.unarchive")),

    delete: (project) => button(project, t("admin.projects.delete"), (self) =>
      confirmDelete(root, project.name, () => run(self, async () => {
        await deleteProject(project.name, { signal });
        await reload();
        notice.say(t("admin.projects.nowDeleted", { name: project.name }));
      })), "btn btn-danger"),
  };

  draw();       // last: it needs BUTTONS, a constant, which is only there once the line that makes it has run
}

/**
 * The numbers under the bar: annotations, images without a file (only if any), last activity.
 * (project.js draws the same facts, so they are the same words in both places.)
 */
export function factsList(project) {
  return el("dl", { class: "facts" },
    el("dt", {}, t("admin.facts.annotations")),
    el("dd", {}, String(project.annotations)),
    project.images_missing > 0 ? el("dt", { class: "warning" }, t("admin.facts.missing")) : null,
    project.images_missing > 0 ? el("dd", { class: "warning" }, String(project.images_missing)) : null,
    el("dt", {}, t("admin.facts.lastActivity")),
    el("dd", {}, project.last_activity ? formatDateTime(project.last_activity) : t("admin.facts.noActivity")));
}
