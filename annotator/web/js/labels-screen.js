/**
 * labels-screen.js: the labels of a project. Renaming them, and deleting the ones no annotation uses.
 *
 * The label picker makes labels while the expert works; this screen tidies the list afterwards.
 * It is opened from the project picker (each project has its own labels) at `#/p/<project>/labels`.
 *
 *     GET    /api/projects/{p}/labels          [{label_id, name, color, n_uses}]  most recently used first
 *     PATCH  /api/projects/{p}/labels/{id}     {name}  -> the label
 *     DELETE /api/projects/{p}/labels/{id}            -> the label that was deleted
 *
 * Each row shows the label's colour, its name and how many annotations use it, with two buttons:
 *
 *  - **Rename**: the row becomes a text field with the name in it. Annotations point to a label by
 *    its number, never by its name, so the new name is at once the name on every annotation that
 *    uses it (in the panel of every image, and in the next export). A name that another label
 *    already has, however it is written (accents, capitals and spaces do not count), is refused
 *    (409 `exists`), and the screen says which label has it. (The server checks near matches only
 *    when a label is made, in the picker; a rename is not asked "did you mean...?".)
 *  - **Delete**: asked first. A label that annotations use, deleted ones included (they keep their
 *    history), cannot be deleted: the server answers 409 `in_use`, shown as "em uso — não pode ser
 *    excluída".
 *
 * After each change the list is read again from the server, so the counts and the order are its own.
 */

import { api, apiPath } from "./api.js";
import { errorText } from "./errors.js";
import { t } from "./i18n.js";
import { hashFor } from "./routes.js";
import { el, pageHeader, showSheet, swatch } from "./ui.js";

/** The longest label name the server takes (annotator/annotator/domain/labels.py MAX_NAME_LENGTH). */
const MAX_NAME_LENGTH = 40;

/** @param {import("./main.js").ScreenContext} context */
export async function labelsScreen({ root, params, signal }) {
  const { project } = params;
  const labelsPath = apiPath("projects", project, "labels");

  // The first list comes before anything is drawn: if it cannot be read, the router says so.
  let labels = await api(labelsPath, { signal });

  const list = el("ul", { class: "list labels-list" });
  const notice = el("p", { class: "notice", role: "status", hidden: true });
  root.replaceChildren(
    el("div", { class: "page" },
      pageHeader({ title: t("labels.title"), backHref: hashFor.projects(), backLabel: `← ${t("projects.title")}` }),
      el("p", { class: "muted" }, project),
      notice,
      list));
  showList();

  /** Draw the list again, with `editing` (a label's id) open for renaming. */
  function showList(editing = null) {
    list.replaceChildren(...(labels.length === 0
      ? [el("li", { class: "card muted" }, t("labels.empty"))]
      : labels.map((label) => (label.label_id === editing ? renameRow(label) : labelRow(label)))));
  }

  /** One label: colour, name, uses, and its two buttons. */
  function labelRow(label) {
    return el("li", { class: "label-row" },
      swatch(label.color),
      el("strong", { class: "label-name" }, label.name),
      el("span", { class: "muted" }, usesText(label.n_uses)),
      el("div", { class: "label-actions" },
        el("button", { class: "btn", type: "button", onclick: () => showList(label.label_id) }, t("labels.rename")),
        el("button", { class: "btn", type: "button", onclick: () => askDelete(label) }, t("labels.delete"))));
  }

  /** A label being renamed: a field with its name, "Save" and "Cancel". */
  function renameRow(label) {
    const field = el("input", {
      type: "text",
      value: label.name,
      "aria-label": t("labels.newName", { name: label.name }),
      autocapitalize: "sentences",
      autocomplete: "off",
      autocorrect: "off",
      spellcheck: "false",
      enterkeyhint: "done",
      maxlength: MAX_NAME_LENGTH,
    });
    const saveButton = el("button", { class: "btn btn-primary", type: "submit" }, t("labels.save"));
    const row = el("li", { class: "label-row" },
      el("form", {
        class: "rename-form",
        novalidate: true,
        onsubmit: (event) => {
          event.preventDefault();
          saveButton.disabled = true;
          rename(label, field.value).finally(() => {
            saveButton.disabled = false;
          });
        },
      },
      swatch(label.color),
      field,
      saveButton,
      el("button", { class: "btn", type: "button", onclick: () => showList() }, t("common.cancel"))));
    queueMicrotask(() => field.focus());      // once the row is on the page
    return row;
  }

  /** PATCH the new name; on success read the list again. */
  async function rename(label, text) {
    try {
      const renamed = await api(apiPath("projects", project, "labels", String(label.label_id)),
        { method: "PATCH", json: { name: text }, signal });
      await reload();
      say(t("labels.renamed", { name: renamed.name }));
    } catch (error) {
      if (signal.aborted) return;
      const other = error?.status === 409 && error.body?.error === "exists" ? error.body.label : null;
      say(other ? t("labels.exists", { name: other.name }) : errorText(error), true);
    }
  }

  /** Ask, then DELETE. A label in use is refused by the server, and the screen says so. */
  function askDelete(label) {
    showSheet(root, {
      title: t("labels.deleteQuestion", { name: label.name }),
      actions: [
        { label: t("common.cancel"), primary: true, onClick: () => {} },
        { label: t("labels.delete"), onClick: () => remove(label) },
      ],
    });
  }

  async function remove(label) {
    try {
      await api(apiPath("projects", project, "labels", String(label.label_id)), { method: "DELETE", signal });
      await reload();
      say(t("labels.deleted", { name: label.name }));
    } catch (error) {
      if (signal.aborted) return;
      say(t("labels.problem", { name: label.name, problem: errorText(error) }), true);
    }
  }

  async function reload() {
    labels = await api(labelsPath, { signal });
    showList();
  }

  /** A line over the list: what was done, or (in red) what went wrong. */
  function say(text, isProblem = false) {
    notice.textContent = text;
    notice.className = isProblem ? "notice error" : "notice";
    notice.hidden = false;
  }
}

/** "sem uso", "1 uso", "3 usos": how many annotations use a label (deleted ones included). */
function usesText(count) {
  if (count === 0) return t("labels.usesNone");
  if (count === 1) return t("labels.usesOne");
  return t("labels.uses", { count });
}
