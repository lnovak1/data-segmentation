/**
 * logic.js: what the admin page decides, apart from drawing it. Plain data in, plain data out.
 *
 * The admin page (web/admin/index.html) is made of screens that draw page elements, and those can only be
 * checked in a browser. The small decisions they make on the way do not need one, so they live here, where
 * Node can load them and `annotator/tests/js/admin-logic.test.mjs` can check each:
 *
 *     parseAdminHash(hash)     which screen an address asks for, and with what ("#/project/dev" -> the project "dev")
 *     adminHashFor             the addresses of the screens, built the other way (so no screen writes one by hand)
 *     moveItem(list, i, d)     the list with the item at i moved one place up (-1) or down (+1)
 *     projectBody(fields)      the body of a "check" or "create" request, from what the form holds
 *     canCreate(report)        whether the report of a check allows Create: it has no problem
 *     projectActions(project)  the buttons of a project's card, in order, by name: ["settings", "refresh", ...]
 *     exportBody(unfinished)   the body of an export request: {include_unfinished: false}
 *     formatBytes(n)           a size for a person to read: 1536 -> "1.5 KB"
 *     backupKind(file)         "auto", "manual" or "pre-restore", from the name of a backup file
 *     backupKindText(kind)     the words for a kind of backup, in the current language: "Manual"
 *     adminErrorText(error)    the sentence for a request that failed, in the admin's words
 *
 * **The addresses.** Like the iPad's page, this one is a single HTML file, and the screen showing is written in the
 * hash of the address, the part after "#" (http://localhost:8765/admin/#/project/dev):
 *
 *     #/                       the projects list (also the answer to an address that is none of ours)
 *     #/new                    the new-project form
 *     #/project/<name>         one project: its settings, refresh, export, archive and delete
 *     #/login                  the login (#/login?next=... says where to go afterwards)
 *
 * **Why `next`.** The admin's session ends 12 hours after the login, wherever the admin is. The first request after
 * that is answered 401, and the page shows the login; with `next` it brings the admin back to where he was (and the
 * form he was filling in is still there: see new-project.js).
 *
 * Like the other plain modules of the page, this one touches the browser only inside its functions, never when it is
 * loaded, so that Node can load it for the tests.
 */

import { errorText } from "../errors.js";
import { hasKey, t } from "../i18n.js";

const encode = encodeURIComponent;

/** Builds the address of each screen. Names are encoded, so any name is safe in an address. */
export const adminHashFor = {
  projects: () => "#/",
  new: () => "#/new",
  /** @param {string} name a project's name */
  project: (name) => `#/project/${encode(name)}`,
  /** @param {string} [next] the address to go to after logging in */
  login: (next) => (next ? `#/login?next=${encode(next)}` : "#/login"),
};

/**
 * Read an address.
 *
 *     parseAdminHash("#/project/Caries%20X")   // {screen: "project", params: {name: "Caries X"}}
 *     parseAdminHash("#/new")                  // {screen: "new", params: {}}
 *     parseAdminHash("#/nowhere")              // {screen: "projects", params: {}}
 *
 * An address that is none of ours is not an error: the page has one home, the list, and shows it.
 *
 * @param {string} [hash] what `location.hash` says, with or without the "#"
 * @returns {{screen: "projects" | "new" | "project" | "login", params: Record<string, string>}} `params` holds
 *   the name written in the address ({name}) or, for the login, the address to return to ({next}), if it is safe
 */
export function parseAdminHash(hash = "") {
  const home = { screen: "projects", params: {} };
  const text = String(hash).replace(/^#/, "");
  const cut = text.indexOf("?");
  const path = cut === -1 ? text : text.slice(0, cut);
  const query = new URLSearchParams(cut === -1 ? "" : text.slice(cut + 1));

  // Only the slashes at the two ends are dropped: "project//x" has an empty name in the middle, and that is
  // not an address of ours.
  const trimmed = path.replace(/^\/+|\/+$/g, "");
  let parts;
  try {
    parts = trimmed === "" ? [] : trimmed.split("/").map(decodeURIComponent);
  } catch {
    return home;      // a "%" that is not followed by two hex digits
  }

  if (parts.length === 0) return home;
  if (parts.length === 1 && parts[0] === "new") return { screen: "new", params: {} };
  if (parts.length === 1 && parts[0] === "login") {
    const next = query.get("next");
    return { screen: "login", params: safeTarget(next) ? { next } : {} };
  }
  if (parts.length === 2 && parts[0] === "project" && parts[1] !== "") {
    return { screen: "project", params: { name: parts[1] } };
  }
  return home;
}

/**
 * Whether `next` is an address that the login may send the admin to: one of ours, other than the login itself.
 * It comes from the address bar, where anyone can write anything, so a text that is empty, another site or a
 * "javascript:" address is refused.
 */
function safeTarget(next) {
  return typeof next === "string" && next.startsWith("#/") && parseAdminHash(next).screen !== "login";
}

/**
 * The list with the item at `index` moved one place: up (`delta` -1) or down (+1). It is how the queue order is
 * changed, with the up and down buttons of a group. The list it is given is never changed: what comes back is a new
 * list, also when nothing moves (the first item up, the last one down, an index that is not in the list), so that
 * the caller can always keep what it gets.
 *
 *     moveItem(["a", "b", "c"], 2, -1)   // ["a", "c", "b"]
 *     moveItem(["a", "b", "c"], 0, -1)   // ["a", "b", "c"]: already first
 *
 * @param {string[]} list
 * @param {number} index
 * @param {-1 | 1} delta
 * @returns {string[]}
 */
export function moveItem(list, index, delta) {
  const moved = [...list];
  const target = index + delta;
  const inside = (place) => Number.isInteger(place) && place >= 0 && place < moved.length;
  if (!inside(index) || !inside(target)) return moved;
  const [item] = moved.splice(index, 1);
  moved.splice(target, 0, item);
  return moved;
}

/**
 * The body of a request to check or to create a project, from what the form holds.
 *
 * The server names its fields with underscores (`images_dir`), the form with camel case (`imagesDir`). The two
 * required fields are always sent, even empty: the server reports what is wrong with them, in the words of its report.
 * The optional ones are left out when they are empty, which is how the server is told "none": no boxes file, no queue
 * file, and, for the queue order, "as the queue file lists its groups". An empty *list* is not empty in that sense:
 * it says that no group counts, so it is kept. The name is trimmed (a name cannot have blanks, so a blank there is
 * only a slip of the finger).
 *
 * @param {{name: string, imagesDir: string, boxesFile?: string | null, queueFile?: string | null,
 *   queueOrder?: string[] | null}} fields
 * @returns {{name: string, images_dir: string, boxes_file?: string, queue_file?: string, queue_order?: string[]}}
 */
export function projectBody({ name, imagesDir, boxesFile, queueFile, queueOrder }) {
  const body = { name: String(name ?? "").trim(), images_dir: imagesDir ?? "" };
  if (boxesFile) body.boxes_file = boxesFile;
  if (queueFile) body.queue_file = queueFile;
  if (Array.isArray(queueOrder)) body.queue_order = [...queueOrder];
  return body;
}

/**
 * Whether the report of a check allows Create: it has no problem. (A warning does not stop a project from being
 * made.) No report, or one that does not have a list of problems, does not allow it: the admin has to check first.
 *
 * @param {{problems?: string[]} | null | undefined} report as the server gives it (`POST /api/admin/projects/check`)
 * @returns {boolean}
 */
export function canCreate(report) {
  return Array.isArray(report?.problems) && report.problems.length === 0;
}

/**
 * The buttons that a project has, in order, each by the name of what it does. The projects list shows them on every
 * card, and the project's own screen offers the same things, so what is shown, and when, is decided here, once:
 *
 *     projectActions({archived: false, can_delete: true})    // ["settings", "refresh", "export", "archive", "delete"]
 *     projectActions({archived: true, can_delete: false})    // ["settings", "refresh", "export", "unarchive"]
 *
 * An archived project is offered "unarchive" and a live one "archive", never both. "delete" is there only when the
 * project may be deleted (`can_delete` of its summary: no annotation, not even a deleted one, and no verdict on a box),
 * so that nobody is offered what the server will refuse. "export" is always there, an archived project's too: archiving
 * only hides the project from the expert, and a study that is over is archived and then exported. A summary that does
 * not say is read as the plain case: not archived, not to be deleted.
 *
 * Each name needs its button in `BUTTONS` of projects.js, which draws them, and a test reads that file to see that
 * none is missing.
 *
 * @param {{archived?: boolean | null, can_delete?: boolean | null}} project as the server gives it
 * @returns {("settings" | "refresh" | "export" | "archive" | "unarchive" | "delete")[]}
 */
export function projectActions(project) {
  return [
    "settings",
    "refresh",
    "export",
    project.archived ? "unarchive" : "archive",
    ...(project.can_delete ? ["delete"] : []),
  ];
}

/**
 * The body of a request to export a project (`POST /api/admin/projects/{p}/exports`): `{include_unfinished}`.
 *
 * The server's bodies are strict, so the field is always a real boolean: `true` only for `true` itself, and `false`
 * for anything else, so that a value a bug left undefined, or the text "true", can never export more than was asked.
 * `false` is the default scope, the images that are done; `true` puts every image of the project in the file.
 *
 * @param {unknown} [includeUnfinished] the checkbox: "include unfinished images"
 * @returns {{include_unfinished: boolean}}
 */
export function exportBody(includeUnfinished) {
  return { include_unfinished: includeUnfinished === true };
}

const UNITS = ["B", "KB", "MB", "GB", "TB"];

/**
 * A size for a person to read, as the Finder writes one: units of a thousand, one decimal below 10, none above.
 *
 *     formatBytes(1536)        // "1.5 KB"
 *     formatBytes(12_345)      // "12 KB"
 *     formatBytes(999_999)     // "1 MB"   (never "1000 KB")
 *
 * The decimal separator is always a point: it is a technical figure, and the same in both languages.
 *
 * @param {number} bytes
 * @returns {string} "—" for what is not a size (no number, negative)
 */
export function formatBytes(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1000) return `${Math.round(bytes)} B`;

  let unit = 0;
  let value = bytes;
  while (value >= 1000 && unit < UNITS.length - 1) {
    value /= 1000;
    unit += 1;
  }
  let text = shortNumber(value);
  if (Number(text) >= 1000 && unit < UNITS.length - 1) {      // 999.7 KB rounds to 1000: that is 1 MB
    value /= 1000;
    unit += 1;
    text = shortNumber(value);
  }
  return `${text} ${UNITS[unit]}`;
}

/** 1.5 -> "1.5", 12.3 -> "12", 2 -> "2": one decimal below 10, and not even a ".0". */
function shortNumber(value) {
  return value < 10 ? value.toFixed(1).replace(/\.0$/, "") : String(Math.round(value));
}

/**
 * The kind of a backup, from the prefix of its file name: `auto-20261012-181500Z.dump` was made when the server
 * started, `manual-...` by the button or the `backup` command, and `pre-restore-...` by `restore`, before it changed
 * anything. A name that is none of these (not a backup of ours) has no kind.
 *
 * @param {string} file
 * @returns {"auto" | "manual" | "pre-restore" | null}
 */
export function backupKind(file) {
  const found = typeof file === "string" ? /^(auto|manual|pre-restore)-.+\.dump$/.exec(file) : null;
  return found ? found[1] : null;
}

/**
 * The words for a kind of backup, in the current language: "Automático" / "Automatic", "Manual", "Antes de restaurar" /
 * "Before a restore". The server says the kind (`GET /api/admin/backups`); a kind this page has no words for (a newer
 * server) is shown as the server wrote it, and nothing at all as an empty text, never as the bare key of a missing text.
 *
 * @param {unknown} kind
 * @returns {string}
 */
export function backupKindText(kind) {
  if (typeof kind !== "string") return "";
  const key = `admin.backups.kind.${kind}`;
  return hasKey(key) ? t(key) : kind;
}

/**
 * The sentence to show for a request that failed, in the current language.
 *
 * The admin page has its own sentence for the codes of the admin API (`admin.error.<code>` in i18n.js). It needs
 * them because two of the codes mean something else here than on the iPad's page: `exists` is a *project* with
 * that name, there a label, and `in_use` is a project that has work in it, there a label that annotations use.
 * For every other code the sentences of errors.js are good as they are (a wrong passcode, a project that is not
 * there), and are used.
 *
 * @param {unknown} error usually an ApiError, but a bug in the page can end up here too
 * @returns {string}
 */
export function adminErrorText(error) {
  const code = error?.body?.error;
  if (typeof code === "string" && hasKey(`admin.error.${code}`)) {
    return t(`admin.error.${code}`, { message: error.body.message ?? error.message ?? "" });
  }
  return errorText(error);
}
