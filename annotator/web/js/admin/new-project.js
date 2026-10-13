/**
 * new-project.js: the form that makes a project.
 *
 *     GET  /api/admin/data               {folders: [{path, images}], json_files: [path]}    what the dropdowns offer
 *     POST /api/admin/projects/check     {name, images_dir, boxes_file?, queue_file?, queue_order?} -> report
 *     POST /api/admin/projects           the same body -> the new project (201)
 *
 * A project is made from files of the data folder, which the server reads and never writes. The admin does not type
 * paths: the **images folder**, the **boxes file** and the **queue file** are chosen from dropdowns, filled with what
 * the data folder holds (a folder is offered only if it directly holds pictures; the two files are the `.json` files).
 * The boxes file and the queue file are optional.
 *
 * **Check, then Create.** *Check* asks the server to look at everything the request is made from, and writes nothing.
 * Its answer, the *report*, is shown below the form: how many images and boxes the project would have, **every problem**
 * it found (they block the creation), and the warnings (they do not). *Create* is out of use until a check has found no
 * problem (`canCreate`). The server does not trust the check: Create looks at the request again, and if something
 * changed meanwhile it answers 409 `project_problems` with a new report, which is shown the same way.
 *
 * **Changing anything clears the report.** A report is true of the request that was checked, so the moment a field
 * changes (or a group of the queue order moves) the report is thrown away and Create is out of use again: what Create
 * would make is always what the last check looked at.
 *
 * **The queue order.** When a queue file is chosen, the check fills in the order of its groups, as the file lists them
 * (`report.queue_order`), and shows it as a list with up and down buttons (`orderEditor`, project.js). The group at the
 * top is worked on first. Once the admin has moved a group the order is his, and later checks leave it alone; choosing
 * another queue file starts again. Right after a check, each group says how many images the queue puts in it.
 *
 * **What has been typed lives outside the screen** (`draft`), so that changing the language, which draws the screen again,
 * and a session that ran out in the middle (the login brings the admin back here) do not empty the form.
 * It is emptied when the project has been made.
 */

import { api, apiPath } from "../api.js";
import { t } from "../i18n.js";
import { navigate } from "../routes.js";
import { el, pageHeader } from "../ui.js";
import { sentenceList } from "./actions.js";
import { adminErrorText, adminHashFor, canCreate, projectBody } from "./logic.js";
import { orderEditor } from "./project.js";

/** The longest project name the server takes (annotator/annotator/domain/projects.py). */
const MAX_NAME_LENGTH = 64;

/**
 * The form as the admin left it. `orderEdited` is true once he has moved a group; `report` is the last check;
 * `revision` counts the changes, so that the answer to a check that was asked before the last change can be told
 * from the answer to the form as it is now (see `check`).
 */
const draft = emptyDraft();

function emptyDraft() {
  return {
    name: "", imagesDir: "", boxesFile: "", queueFile: "", queueOrder: null, orderEdited: false, report: null,
    revision: 0,
  };
}

/** @param {{root: HTMLElement, signal: AbortSignal}} context */
export async function newProjectScreen({ root, signal }) {
  const data = await api(apiPath("admin", "data"), { signal });

  // --- the fields. Their values come from the draft; a file that is not offered any more (the data folder changed)
  // is dropped from it, as the dropdown cannot show it.
  const nameField = el("input", {
    name: "name",
    type: "text",
    autocomplete: "off",
    autocapitalize: "none",
    autocorrect: "off",
    spellcheck: "false",
    enterkeyhint: "go",
    maxlength: MAX_NAME_LENGTH,
    oninput: () => changed(() => { draft.name = nameField.value; }),
  });
  nameField.value = draft.name;

  const imagesField = dropdown("imagesDir",
    [{ value: "", text: t("admin.new.choose") },
      ...data.folders.map((folder) => ({
        value: folder.path, text: t("admin.new.folder", { path: folder.path, count: folder.images }),
      }))]);
  const boxesField = dropdown("boxesFile", jsonOptions(data.json_files));
  const queueField = dropdown("queueFile", jsonOptions(data.json_files), () => {
    draft.queueOrder = null;              // the order was the old file's groups
    draft.orderEdited = false;
  });

  const orderHost = el("div", {});
  const reportHost = el("div", { "aria-live": "polite" });
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const checkButton = el("button", { class: "btn btn-primary", type: "submit" }, t("admin.new.check"));
  const createButton = el("button", { class: "btn btn-primary", type: "button", onclick: () => create() },
    t("admin.new.create"));
  const createHint = el("p", { class: "muted small" }, t("admin.new.createHint"));

  root.replaceChildren(
    el("div", { class: "page page-form" },
      pageHeader({ title: t("admin.new.title"), backHref: adminHashFor.projects(), backLabel: t("admin.new.back") }),
      el("form", { class: "card", novalidate: true, onsubmit: (event) => { event.preventDefault(); check(); } },
        el("p", { class: "muted" }, t("admin.new.intro")),
        el("label", { class: "field" }, el("span", {}, t("admin.new.name")), nameField,
          el("small", { class: "muted" }, t("admin.new.nameHint"))),
        el("label", { class: "field" }, el("span", {}, t("admin.new.imagesDir")), imagesField),
        data.folders.length === 0 ? el("p", { class: "error" }, t("admin.new.noFolders")) : null,
        el("label", { class: "field" }, el("span", {}, t("admin.new.boxesFile")), boxesField),
        el("label", { class: "field" }, el("span", {}, t("admin.new.queueFile")), queueField),
        orderHost,
        problem,
        el("div", { class: "actions" }, checkButton, createButton),
        createHint),
      reportHost));
  update();
  nameField.focus();

  // --- what the fields do

  /** A `<select>` for one field of the draft. `onPick` runs, before the report is thrown away, when the choice changes. */
  function dropdown(field, options, onPick = () => {}) {
    const select = el("select", { name: field, onchange: () => changed(() => { draft[field] = select.value; onPick(); }) },
      options.map((option) => el("option", { value: option.value }, option.text)));
    select.value = draft[field];
    if (select.value !== draft[field]) draft[field] = select.value = "";        // not offered any more
    return select;
  }

  /** The `.json` files of the data folder for a dropdown that may also be left empty. */
  function jsonOptions(files) {
    return [{ value: "", text: t("admin.new.none") }, ...files.map((file) => ({ value: file, text: file }))];
  }

  /**
   * The admin changed something: do it, throw the report away, and show what follows from that. The list of the queue
   * order is drawn again too, unless it is the list that changed: it has drawn itself, and the keyboard's focus is in it.
   */
  function changed(change, { redrawOrder = true } = {}) {
    change();
    draft.revision += 1;
    draft.report = null;
    problem.hidden = true;
    update({ redrawOrder });
  }

  // --- what is shown under the fields: the queue order, the report, and which buttons can be pressed

  function update({ redrawOrder = true } = {}) {
    if (redrawOrder) orderHost.replaceChildren(...(queueOrderBox() ?? []));
    reportHost.replaceChildren(...(reportBox() ?? []));
    checkButton.disabled = !(draft.name.trim() && draft.imagesDir);
    createButton.disabled = !canCreate(draft.report);
    createHint.hidden = canCreate(draft.report);
  }

  /** The queue order, once it is known; before that, what to do to learn it. Nothing for a project with no queue file. */
  function queueOrderBox() {
    if (!draft.queueFile) return null;
    const heading = el("h3", {}, t("admin.order.title"));
    if (draft.queueOrder === null) {
      return draft.report ? null : [heading, el("p", { class: "muted" }, t("admin.order.afterCheck"))];
    }
    const counts = Object.fromEntries((draft.report?.groups ?? []).map((group) => [group.name, group.images]));
    return [
      heading,
      el("p", { class: "muted" }, t("admin.order.help")),
      orderEditor({
        order: draft.queueOrder,
        counts,
        onChange: (next) => changed(() => {
          draft.queueOrder = next;
          draft.orderEdited = true;
        }, { redrawOrder: false }),
      }),
    ];
  }

  /** The report of the last check: the counts, the problems (verbatim, they are the server's English), the warnings. */
  function reportBox() {
    const report = draft.report;
    if (report === null) return null;
    return [el("section", { class: "card report section" },
      el("h2", {}, t("admin.report.title")),
      el("p", { class: "progress-text" }, t("admin.report.counts", { images: report.images, boxes: report.boxes })),
      report.problems.length > 0
        ? el("div", { class: "report-problems" }, el("h3", {}, t("admin.report.problems")), sentenceList(report.problems))
        : el("p", { class: "notice notice-success", role: "status" }, t("admin.report.ok")),
      report.warnings.length > 0
        ? el("div", { class: "report-warnings" }, el("h3", {}, t("admin.report.warnings")), sentenceList(report.warnings))
        : null,
      report.problems.length > 0 || report.warnings.length > 0
        ? el("p", { class: "muted small" }, t("admin.report.note"))
        : null)];
  }

  // --- the two requests

  /**
   * Ask the server to look at the request. The order, if the admin has not made it his own, is the file's.
   * The form can still be changed while the server looks; the answer then is about a request that is not the
   * form's any more, and is thrown away, so that a report is never shown for what it is not about.
   */
  async function check() {
    checkButton.disabled = createButton.disabled = true;
    checkButton.textContent = t("admin.new.checking");
    problem.hidden = true;
    const asked = draft.revision;
    try {
      const report = await api(apiPath("admin", "projects", "check"),
        { method: "POST", json: projectBody(draft), signal });
      if (draft.revision !== asked) return;
      draft.report = report;
      if (draft.queueFile && !draft.orderEdited) {
        draft.queueOrder = report.queue_order.length > 0 ? [...report.queue_order] : null;
      }
    } catch (error) {
      if (signal.aborted || error?.name === "AbortError") return;
      showProblem(error);
    } finally {
      checkButton.textContent = t("admin.new.check");
      update();
    }
  }

  /** Make the project, and go to the list where it is. If it has problems now, show the report that says which. */
  async function create() {
    checkButton.disabled = createButton.disabled = true;
    createButton.textContent = t("admin.new.creating");
    problem.hidden = true;
    try {
      await api(apiPath("admin", "projects"), { method: "POST", json: projectBody(draft), signal });
    } catch (error) {
      if (signal.aborted || error?.name === "AbortError") return;
      if (error?.body?.report) draft.report = error.body.report;        // the check, made again by the server
      showProblem(error);
      return;
    } finally {
      createButton.textContent = t("admin.new.create");
      update();
    }
    Object.assign(draft, emptyDraft());
    navigate(adminHashFor.projects());
  }

  function showProblem(error) {
    problem.textContent = adminErrorText(error);
    problem.hidden = false;
  }
}

