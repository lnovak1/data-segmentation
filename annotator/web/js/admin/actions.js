/**
 * actions.js: what the admin can do to a project, and the small pieces that go with doing it.
 *
 * Refresh, Export, Archive/Unarchive and Delete are offered in two places: on each project's card of the list
 * (projects.js) and on the project's own screen (project.js). They are the same actions, so they are written once,
 * here, and both screens use this module. The two cannot come to differ in what a button sends, or in what it does
 * when the server says no. What differs is only where the answer is shown, and that is each screen's own:
 *
 *     refreshProject(name)             POST .../refresh   -> {done: {added, missing, requeued, problems}}
 *                                                            or {failed, lines}: a queue file that cannot be read
 *     exportProject(name, options)     POST .../exports   -> {file, images, annotations, bytes}
 *     listExports(name)                GET  .../exports   -> [{file, created_at, bytes}], newest first
 *     exportDownloadPath(name, file)   the address of one export (a link: the browser saves it)
 *     archiveProject(name, archived)   PATCH {archived}   -> the project's summary
 *     deleteProject(name)              DELETE             -> the project as it was
 *     backUpNow(options)               POST /api/admin/backups -> {file, kind, created_at, bytes}
 *     listBackups(options)             GET  /api/admin/backups -> [{file, kind, created_at, bytes}], newest first
 *     runAction(button, work, ...)     what a button does around a request: busy, a failure told, a stale screen
 *     confirmDelete(host, name, ok)    the sheet that asks before a delete
 *     noticeLine()                     the line at the top of a screen: what was done, or (red) what went wrong
 *     refreshResult(outcome)           what a refresh answered, drawn (showRefreshOutcome: in a sheet)
 *     exportResult(name, result)       what an export made, drawn (showExportOutcome: in a sheet, with its download)
 *     downloadLink(name, file)         the link that saves one export
 *     sentenceList(sentences)          the server's sentences (in English), as a list that can be copied
 *     archiveNotice(summary)           "Project “dev” archived."
 *     exportNotice(result)             "Export ready: 250 images and 412 annotations (1.9 MB)."
 *     backupNotice(made)               "Backup ready: manual-20261012-181500Z.dump (1.9 MB)."
 *
 * Which buttons a project has, and when, is logic.js's (`projectActions`); this module is what they do.
 *
 * Every write sends a JSON body, `{}` when it has nothing to say: the admin's server refuses any other with 415 (api.js).
 * The export's says what it is asked: `{include_unfinished}` (logic.js: `exportBody`).
 *
 * **A refresh that is refused has something to say.** When the queue file cannot be read, the server answers 409
 * `project_problems` with the report of what is wrong. That *is* the answer of that refresh, for the admin to read and
 * to mend the file by, so `refreshProject` gives it back as an outcome (`{failed, lines}`), drawn like the other, and not
 * as an error to tell in one line. Any other failure (the folder is gone: 422, no such project: 404, no network) is an
 * error, and the screen tells it.
 *
 * **A screen can be out of date.** The list was read a minute ago and the expert has flagged a box since: the server
 * says 409 to a Delete. A 409 (or a 404: the project is gone) means that what the screen shows is not what is, so
 * `runAction` reads it again before it says so, and the card that offered Delete does not any more.
 *
 * **An export is a file, and a file is a link.** The server sends an export as an attachment (`Content-Disposition`),
 * so the way to save one is a plain link to its address, with the `download` attribute: the browser sends the admin's
 * cookie as it does with every request to this site, and saves what comes. There is no `fetch` of the file, which would
 * hold all of it in the page's memory. The links are drawn by `downloadLink`, so that the sheet after an export and the
 * list of earlier ones are the same link.
 *
 * Like the other modules of the page, this one touches the browser only inside its functions, never when it is loaded,
 * so that Node can load it for the tests.
 */

import { api, apiPath } from "../api.js";
import { t } from "../i18n.js";
import { el, sheetFrame, showSheet } from "../ui.js";
import { adminErrorText, exportBody, formatBytes } from "./logic.js";

// --------------------------------------------------------------------------- the requests

/**
 * Look at the project's images folder and queue file again (`POST /api/admin/projects/{p}/refresh`).
 *
 * @param {string} name
 * @param {{signal?: AbortSignal}} [options]
 * @returns {Promise<{done: {added: number, missing: number, requeued: number, problems: string[]}}
 *   | {failed: string, lines: string[]}>} what the server answered; `failed` has the sentence for 409 `project_problems`
 *   and the server's own lines of the report
 * @throws {import("../api.js").ApiError} for any other failure
 */
export async function refreshProject(name, { signal } = {}) {
  try {
    return { done: await api(apiPath("admin", "projects", name, "refresh"), { method: "POST", json: {}, signal }) };
  } catch (error) {
    const report = error?.body?.report;
    if (!report) throw error;
    return { failed: adminErrorText(error), lines: report.problems };
  }
}

/**
 * Write the project's annotations as a new COCO file (`POST /api/admin/projects/{p}/exports`).
 *
 * The server reads the database as it was at one moment, so this can be asked while the expert works, and it never
 * overwrites an earlier export: every call makes a file of its own.
 *
 * @param {string} name
 * @param {{includeUnfinished?: boolean, signal?: AbortSignal}} [options] `includeUnfinished` puts every image of the
 *   project in the file, each with its status; left out, only the images that are done are
 * @returns {Promise<{file: string, images: number, annotations: number, bytes: number}>} the new file's name (not a
 *   path), how many images and annotations it holds, and its size
 * @throws {import("../api.js").ApiError} when it fails; 500 `export_failed` is a folder the server cannot write
 */
export function exportProject(name, { includeUnfinished = false, signal } = {}) {
  return api(apiPath("admin", "projects", name, "exports"),
    { method: "POST", json: exportBody(includeUnfinished), signal });
}

/**
 * The project's earlier exports, newest first (`GET /api/admin/projects/{p}/exports`).
 *
 * @param {string} name
 * @param {{signal?: AbortSignal}} [options]
 * @returns {Promise<{file: string, created_at: string, bytes: number}[]>} `created_at` is the second in the file's
 *   name, as a JSON time
 */
export function listExports(name, { signal } = {}) {
  return api(apiPath("admin", "projects", name, "exports"), { signal });
}

/**
 * The address that downloads one export: `GET /api/admin/projects/{p}/exports/{file}`. Both parts are encoded.
 *
 * @param {string} name the project
 * @param {string} file the name of the export, as `exportProject` and `listExports` give it
 * @returns {string}
 */
export function exportDownloadPath(name, file) {
  return apiPath("admin", "projects", name, "exports", file);
}

/**
 * Hide a project from the expert (`archived: true`) or bring it back (`false`): `PATCH /api/admin/projects/{p}`.
 *
 * @param {string} name
 * @param {boolean} archived
 * @param {{signal?: AbortSignal}} [options]
 * @returns {Promise<object>} the project's summary, as it is now
 */
export function archiveProject(name, archived, { signal } = {}) {
  return api(apiPath("admin", "projects", name), { method: "PATCH", json: { archived }, signal });
}

/**
 * Delete a project that has no work in it: `DELETE /api/admin/projects/{p}`. A project that has any is refused (409).
 *
 * @param {string} name
 * @param {{signal?: AbortSignal}} [options]
 * @returns {Promise<object>} the project as it was
 */
export function deleteProject(name, { signal } = {}) {
  return api(apiPath("admin", "projects", name), { method: "DELETE", json: {}, signal });
}

/**
 * Back the database up now, as a manual backup (`POST /api/admin/backups`).
 *
 * The server copies the whole database with `pg_dump`, which reads one consistent snapshot and waits for nobody, so this
 * can be asked while the expert works. It takes the seconds `pg_dump` takes. The body says nothing (`{}`): it is only
 * there to say that the request is JSON, and the server decides the kind of the backup, so that no page can ask for an
 * automatic one (which prunes the older ones).
 *
 * @param {{signal?: AbortSignal}} [options]
 * @returns {Promise<{file: string, kind: string, created_at: string, bytes: number}>} the new file's name (not a path),
 *   its kind ("manual"), the UTC second in its name as a JSON time, and its size
 * @throws {import("../api.js").ApiError} when it fails; 500 `backup_failed` is a folder the server cannot write, or a
 *   `pg_dump` that failed, with the reason in the message
 */
export function backUpNow({ signal } = {}) {
  return api(apiPath("admin", "backups"), { method: "POST", json: {}, signal });
}

/**
 * The backups of every kind, newest first (`GET /api/admin/backups`).
 *
 * @param {{signal?: AbortSignal}} [options]
 * @returns {Promise<{file: string, kind: string, created_at: string, bytes: number}[]>} `kind` is "auto", "manual" or
 *   "pre-restore"; `created_at` is the second in the file's name, as a JSON time
 */
export function listBackups({ signal } = {}) {
  return api(apiPath("admin", "backups"), { signal });
}

/**
 * The line that says what a backup made, in the current language:
 * "Backup ready: manual-20261012-181500Z.dump (1.9 MB)."
 *
 * @param {{file: string, bytes: number}} made as `backUpNow` gives it
 * @returns {string}
 */
export function backupNotice(made) {
  return t("admin.backups.done", { file: made.file, size: formatBytes(made.bytes) });
}

/**
 * The line that says what an archive or an unarchive did, in the current language.
 *
 * @param {{name: string, archived: boolean}} summary the project as it is after the request
 * @returns {string}
 */
export function archiveNotice(summary) {
  return summary.archived
    ? t("admin.project.nowArchived", { name: summary.name })
    : t("admin.project.nowActive", { name: summary.name });
}

/**
 * The line that says what an export made, in the current language:
 * "Export ready: 250 images and 412 annotations (1.9 MB)."
 *
 * @param {{images: number, annotations: number, bytes: number}} result as `exportProject` gives it
 * @returns {string}
 */
export function exportNotice(result) {
  return t("admin.export.done", {
    images: result.images, annotations: result.annotations, size: formatBytes(result.bytes),
  });
}

// --------------------------------------------------------------------------- doing it

/**
 * Do what a button is for: `work`, which asks the server, with the button out of use meanwhile.
 *
 * The notice is cleared first. While `work` runs the button shows `busyText`, if there is one, and afterwards it is
 * exactly as it was. If `work` fails, the failure is told in the notice, in red, in the admin's words
 * (`adminErrorText`), and the screen goes on as it was. Leaving the screen meanwhile (`signal` fires, or the request
 * is aborted) is not a failure and says nothing. After a 409 or a 404 the screen is read again first (`reload`, if
 * given), since what it shows is out of date; if that fails too, it is the first failure that is told.
 *
 * A success says nothing by itself: `work` knows what it did, and says it (`notice.say`).
 *
 * @param {{textContent: string, disabled: boolean}} button
 * @param {() => Promise<void>} work
 * @param {object} [options]
 * @param {AbortSignal} [options.signal] the screen's, which fires when the admin leaves it
 * @param {{say: (text: string, isProblem?: boolean) => void, clear: () => void}} [options.notice]
 * @param {string} [options.busyText] what the button says while `work` runs
 * @param {() => Promise<void>} [options.reload] reads what the screen shows again
 * @returns {Promise<void>} never rejects: a failure is told, not thrown
 */
export async function runAction(button, work, { signal, notice, busyText, reload } = {}) {
  const idle = button.textContent;
  notice?.clear();
  button.disabled = true;
  if (busyText) button.textContent = busyText;
  try {
    await work();
  } catch (error) {
    if (signal?.aborted || error?.name === "AbortError") return;
    if ((error?.status === 409 || error?.status === 404) && reload) {
      try {
        await reload();
      } catch {
        // What matters is the failure told below; the screen stays as it was.
      }
    }
    notice?.say(adminErrorText(error), true);
  } finally {
    button.disabled = false;
    button.textContent = idle;
  }
}

/**
 * The line at the top of a screen that says what was done or, in red, what went wrong. It stays in view while the page
 * is scrolled (`.notice-sticky`): a button far down a page answers up here, and the answer must not be out of sight.
 *
 * @returns {{element: HTMLElement, say: (text: string, isProblem?: boolean) => void, clear: () => void}}
 */
export function noticeLine() {
  const element = el("p", { class: "notice notice-sticky", role: "status", hidden: true });
  return {
    element,
    say(text, isProblem = false) {
      element.textContent = text;
      element.className = isProblem ? "notice notice-sticky error" : "notice notice-sticky";
      element.hidden = false;
    },
    clear() {
      element.hidden = true;
    },
  };
}

/**
 * Ask whether to delete the project, in a sheet over the screen: Cancel (which has the focus) or Delete.
 *
 * @param {HTMLElement} host where to put the sheet: the screen's root, so that it goes away with the screen
 * @param {string} name the project's name
 * @param {() => void} onConfirm what to do if the answer is Delete
 */
export function confirmDelete(host, name, onConfirm) {
  showSheet(host, {
    title: t("admin.project.deleteQuestion", { name }),
    text: t("admin.project.deleteText"),
    actions: [
      { label: t("admin.cancel"), primary: true, onClick: () => {} },
      { label: t("admin.project.deleteConfirm"), onClick: onConfirm },
    ],
  });
}

// --------------------------------------------------------------------------- showing what a refresh said

/**
 * What a refresh answered, drawn: the three counts and the files that were skipped, or why it could not be done.
 * The sentences are the server's, in English, and are shown as they are.
 *
 * @param {{done: {added: number, missing: number, requeued: number, problems: string[]}}
 *   | {failed: string, lines: string[]}} outcome as `refreshProject` gives it
 * @returns {HTMLElement}
 */
export function refreshResult(outcome) {
  if (outcome.failed !== undefined) {
    return el("div", { class: "report report-problems", role: "alert" },
      el("h3", {}, t("admin.project.refreshProblems")),
      el("p", { class: "error" }, outcome.failed),
      sentenceList(outcome.lines));
  }
  const { added, missing, requeued, problems } = outcome.done;
  return el("div", { class: "report", role: "status" },
    el("dl", { class: "facts" },
      el("dt", {}, t("admin.project.refreshAdded")), el("dd", {}, String(added)),
      el("dt", {}, t("admin.project.refreshMissing")), el("dd", {}, String(missing)),
      el("dt", {}, t("admin.project.refreshRequeued")), el("dd", {}, String(requeued))),
    problems.length > 0
      ? el("div", { class: "report-warnings" }, el("h3", {}, t("admin.project.refreshSkipped")), sentenceList(problems))
      : null);
}

/**
 * What a refresh answered, in a sheet over the screen (the list has no card of its own for it, as the project's screen
 * has), with a Close button that has the focus.
 *
 * @param {HTMLElement} host where to put the sheet: the screen's root
 * @param {string} name the project's name
 * @param {Parameters<typeof refreshResult>[0]} outcome
 */
export function showRefreshOutcome(host, name, outcome) {
  const close = el("button", { class: "btn btn-primary", type: "button" }, t("admin.close"));
  const sheet = sheetFrame(host, { title: t("admin.projects.refreshOf", { name }), className: "sheet-report" },
    refreshResult(outcome),
    el("div", { class: "actions" }, close));
  close.addEventListener("click", sheet.close);
  close.focus();
}

// --------------------------------------------------------------------------- showing what an export made

/**
 * The link that downloads one export: a button-shaped link to the file's address, which the browser saves.
 *
 * @param {string} name the project
 * @param {string} file the name of the export
 * @param {string} [className] the link's classes ("btn" by default; "btn btn-primary" for the one that matters most)
 * @returns {HTMLElement}
 */
export function downloadLink(name, file, className = "btn") {
  return el("a", {
    class: className,
    href: exportDownloadPath(name, file),
    download: file,
    "aria-label": t("admin.export.downloadOf", { file }),
  }, t("admin.export.download"));
}

/**
 * What an export made, drawn: the file's name, how many images and annotations it holds, its size, and where it is.
 *
 * @param {string} name the project
 * @param {{file: string, images: number, annotations: number, bytes: number}} result as `exportProject` gives it
 * @returns {HTMLElement}
 */
export function exportResult(name, result) {
  return el("div", { class: "report", role: "status" },
    el("dl", { class: "facts" },
      el("dt", {}, t("admin.export.file")), el("dd", { class: "selectable" }, result.file),
      el("dt", {}, t("admin.export.images")), el("dd", {}, String(result.images)),
      el("dt", {}, t("admin.facts.annotations")), el("dd", {}, String(result.annotations)),
      el("dt", {}, t("admin.export.size")), el("dd", {}, formatBytes(result.bytes))),
    el("p", { class: "muted small selectable export-where" }, t("admin.export.where", { name })));
}

/**
 * What an export made, in a sheet over the screen (the list has no card of its own for it, as the project's screen
 * has), with the link that downloads it, which has the focus, and a Close button.
 *
 * @param {HTMLElement} host where to put the sheet: the screen's root
 * @param {string} name the project's name
 * @param {{file: string, images: number, annotations: number, bytes: number}} result as `exportProject` gives it
 * @param {{note?: string}} [options] `note` is a sentence under the facts: what the export left out
 */
export function showExportOutcome(host, name, result, { note } = {}) {
  const close = el("button", { class: "btn", type: "button" }, t("admin.close"));
  const download = downloadLink(name, result.file, "btn btn-primary");
  const sheet = sheetFrame(host, { title: t("admin.projects.exportOf", { name }), className: "sheet-report" },
    exportResult(name, result),
    note ? el("p", { class: "muted small" }, note) : null,
    el("div", { class: "actions" }, close, download));
  close.addEventListener("click", sheet.close);
  download.focus();
}

/**
 * The sentences of a report, as the server wrote them (in English), as a list the admin can select and copy.
 *
 * @param {string[]} sentences
 * @returns {HTMLElement}
 */
export function sentenceList(sentences) {
  return el("ul", { class: "report-list" }, sentences.map((sentence) => el("li", { class: "selectable" }, sentence)));
}
