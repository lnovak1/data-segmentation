/**
 * Tests for web/js/admin/logic.js: the decisions of the admin page that need no browser.
 *
 * The admin page (web/admin/index.html) is made of screens that draw page elements, and those are checked in a
 * browser. What it decides on the way is plain data in, plain data out, and is tested here: which screen an address
 * asks for, how the queue order is moved, what a new-project request is made of, whether the report allows Create,
 * which buttons a project's card has, what an export request is made of, how a size is written, what kind a
 * backup is, and which sentence a failed request gets. There is one test for each function, and one that loads
 * the screens, to see that every module they import is there.
 * Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { ApiError } from "../../web/js/api.js";
import { setLang } from "../../web/js/i18n.js";
import {
  adminErrorText,
  adminHashFor,
  backupKind,
  backupKindText,
  canCreate,
  exportBody,
  formatBytes,
  moveItem,
  parseAdminHash,
  projectActions,
  projectBody,
} from "../../web/js/admin/logic.js";

const ADMIN_JS = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "web", "js", "admin");

// --------------------------------------------------------------------------- parseAdminHash

test("parseAdminHash: the empty address, # and #/ are the projects list", () => {
  for (const hash of ["", "#", "#/", "#//", undefined]) {
    assert.deepEqual(parseAdminHash(hash), { screen: "projects", params: {} }, `"${hash}"`);
  }
});

test("parseAdminHash: each screen's address is read as that screen", () => {
  assert.deepEqual(parseAdminHash("#/new"), { screen: "new", params: {} });
  assert.deepEqual(parseAdminHash("#/login"), { screen: "login", params: {} });
  assert.deepEqual(parseAdminHash("#/project/dev"), { screen: "project", params: { name: "dev" } });
});

test("parseAdminHash: the name of a project is decoded", () => {
  assert.deepEqual(parseAdminHash("#/project/Caries%20X"), { screen: "project", params: { name: "Caries X" } });
  assert.deepEqual(parseAdminHash("#/project/a%2Fb%23c"), { screen: "project", params: { name: "a/b#c" } });
});

test("parseAdminHash: a trailing slash makes no difference", () => {
  assert.equal(parseAdminHash("#/new/").screen, "new");
  assert.equal(parseAdminHash("#/project/dev/").screen, "project");
});

test("parseAdminHash: an address that is none of ours is the projects list, never an error", () => {
  for (const hash of ["#/nowhere", "#/project", "#/project/", "#/project//x", "#/project/a/b", "#/new/x",
    "#/login/x", "#/p/dev", "#/project/%E0%A4%A", "junk"]) {
    assert.deepEqual(parseAdminHash(hash), { screen: "projects", params: {} }, hash);
  }
});

test("parseAdminHash: the login says where to go afterwards, if that is an address of ours", () => {
  const back = "#/project/dev";
  assert.deepEqual(parseAdminHash(adminHashFor.login(back)), { screen: "login", params: { next: back } });
  assert.deepEqual(parseAdminHash(adminHashFor.login("#/new")).params, { next: "#/new" });
  // the address to return to is itself written with encoded names: it must come back exactly as it went
  const odd = adminHashFor.project("a&b?c=d%e");
  assert.deepEqual(parseAdminHash(adminHashFor.login(odd)), { screen: "login", params: { next: odd } });
  // `next` comes from the address bar, where anyone can write anything: only our own addresses are kept
  for (const next of ["", "dev", "https://example.com", "javascript:alert(1)", "#/login", "#/login?next=%23%2F"]) {
    assert.deepEqual(parseAdminHash(`#/login?next=${encodeURIComponent(next)}`), { screen: "login", params: {} }, next);
  }
});

// --------------------------------------------------------------------------- adminHashFor

test("adminHashFor builds the four addresses, and parseAdminHash reads back whatever it built", () => {
  assert.equal(adminHashFor.projects(), "#/");
  assert.equal(adminHashFor.new(), "#/new");
  assert.equal(adminHashFor.project("dev-plain"), "#/project/dev-plain");
  assert.equal(adminHashFor.login(), "#/login");
  for (const name of ["dev", "Caries X", "100%", "x#y", "q?z", "ação", "a/b", "a+b", "(1)"]) {
    assert.deepEqual(parseAdminHash(adminHashFor.project(name)), { screen: "project", params: { name } }, name);
  }
  assert.equal(parseAdminHash(adminHashFor.new()).screen, "new");
  assert.equal(parseAdminHash(adminHashFor.projects()).screen, "projects");
});

// --------------------------------------------------------------------------- moveItem

test("moveItem moves an item one place, up or down", () => {
  assert.deepEqual(moveItem(["a", "b", "c"], 2, -1), ["a", "c", "b"]);
  assert.deepEqual(moveItem(["a", "b", "c"], 0, 1), ["b", "a", "c"]);
  assert.deepEqual(moveItem(["a", "b", "c"], 1, 1), ["a", "c", "b"]);
  assert.deepEqual(moveItem(["a", "b", "c"], 1, -1), ["b", "a", "c"]);
});

test("moveItem past either end gives a copy that has not changed", () => {
  const list = ["a", "b", "c"];
  const up = moveItem(list, 0, -1);
  const down = moveItem(list, 2, 1);

  assert.deepEqual(up, ["a", "b", "c"]);
  assert.deepEqual(down, ["a", "b", "c"]);
  assert.notEqual(up, list);          // a copy, so that the caller can keep what it gets without a second look
  assert.notEqual(down, list);
});

test("moveItem never changes the list it is given", () => {
  const list = ["a", "b", "c"];
  moveItem(list, 1, 1);
  moveItem(list, 2, -1);
  assert.deepEqual(list, ["a", "b", "c"]);
});

test("moveItem leaves alone an index that is not in the list", () => {
  for (const index of [-1, 3, 99, 1.5, Number.NaN]) {
    assert.deepEqual(moveItem(["a", "b", "c"], index, 1), ["a", "b", "c"], String(index));
  }
  assert.deepEqual(moveItem([], 0, 1), []);
  assert.deepEqual(moveItem(["only"], 0, -1), ["only"]);
});

// --------------------------------------------------------------------------- projectBody

test("projectBody names the fields as the server wants them", () => {
  assert.deepEqual(
    projectBody({
      name: "dev", imagesDir: "dev/images", boxesFile: "dev/boxes.json", queueFile: "dev/splits.json",
      queueOrder: ["test", "train"],
    }),
    {
      name: "dev", images_dir: "dev/images", boxes_file: "dev/boxes.json", queue_file: "dev/splits.json",
      queue_order: ["test", "train"],
    });
});

test("projectBody drops the optional fields that are empty", () => {
  assert.deepEqual(
    projectBody({ name: "dev-plain", imagesDir: "dev-plain/images", boxesFile: "", queueFile: "", queueOrder: null }),
    { name: "dev-plain", images_dir: "dev-plain/images" });
  assert.deepEqual(
    projectBody({ name: "x", imagesDir: "x/images", boxesFile: null, queueFile: undefined }),
    { name: "x", images_dir: "x/images" });
});

test("projectBody keeps the two required fields even when they are empty, for the server to report", () => {
  assert.deepEqual(projectBody({ name: "", imagesDir: "" }), { name: "", images_dir: "" });
});

test("projectBody trims the name, which can only be typed", () => {
  assert.equal(projectBody({ name: "  dev ", imagesDir: "dev/images" }).name, "dev");
});

test("projectBody keeps an empty queue order: it means that no group counts, which is not the same as none given", () => {
  assert.deepEqual(projectBody({ name: "x", imagesDir: "x/images", queueFile: "x/s.json", queueOrder: [] }).queue_order, []);
});

test("projectBody copies the queue order, so that moving an item later cannot change a request already made", () => {
  const order = ["a", "b"];
  const body = projectBody({ name: "x", imagesDir: "x/images", queueFile: "x/s.json", queueOrder: order });
  order.reverse();
  assert.deepEqual(body.queue_order, ["a", "b"]);
});

// --------------------------------------------------------------------------- canCreate

test("canCreate is true for a report with no problem, and for that only", () => {
  assert.equal(canCreate({ problems: [], warnings: [] }), true);
  // a warning does not stop it
  assert.equal(canCreate({ problems: [], warnings: ["the queue order names the group 'val'"] }), true);
  assert.equal(canCreate({ problems: ["images folder: 'x' is not a folder"], warnings: [] }), false);
  assert.equal(canCreate({ problems: ["a", "b"] }), false);
});

test("canCreate is false when there is no report, or one that cannot be trusted", () => {
  for (const report of [null, undefined, {}, { warnings: [] }, { problems: null }, { problems: "none" }, "ok", 0]) {
    assert.equal(canCreate(report), false, JSON.stringify(report));
  }
});

// --------------------------------------------------------------------------- projectActions

test("projectActions lists the buttons of a project's card, in order, by what they do", () => {
  assert.deepEqual(projectActions({ archived: false, can_delete: true }),
    ["settings", "refresh", "export", "archive", "delete"]);
  assert.deepEqual(projectActions({ archived: true, can_delete: true }),
    ["settings", "refresh", "export", "unarchive", "delete"]);
});

test("projectActions: Delete is shown only when it is allowed", () => {
  assert.deepEqual(projectActions({ archived: false, can_delete: false }),
    ["settings", "refresh", "export", "archive"]);
  assert.deepEqual(projectActions({ archived: true, can_delete: false }),
    ["settings", "refresh", "export", "unarchive"]);
});

test("projectActions: Export is always there, between Refresh and Archive, also for an archived project", () => {
  // An archived project keeps all its work, and a finished study is archived and then exported.
  for (const archived of [true, false]) {
    for (const can_delete of [true, false]) {
      const buttons = projectActions({ archived, can_delete });
      assert.equal(buttons[2], "export", JSON.stringify(buttons));
      assert.equal(buttons.indexOf("export"), buttons.indexOf("refresh") + 1);
      assert.ok(buttons.indexOf("export") < buttons.findIndex((name) => name === "archive" || name === "unarchive"));
    }
  }
});

test("projectActions: an archived project is offered Unarchive and never Archive, and a live one the reverse", () => {
  for (const can_delete of [true, false]) {
    const archived = projectActions({ archived: true, can_delete });
    const live = projectActions({ archived: false, can_delete });
    assert.ok(archived.includes("unarchive") && !archived.includes("archive"), JSON.stringify(archived));
    assert.ok(live.includes("archive") && !live.includes("unarchive"), JSON.stringify(live));
  }
});

test("projectActions: Settings and Refresh are always there, first, and no button twice", () => {
  for (const archived of [true, false]) {
    for (const can_delete of [true, false]) {
      const buttons = projectActions({ archived, can_delete });
      assert.deepEqual(buttons.slice(0, 2), ["settings", "refresh"]);
      assert.equal(new Set(buttons).size, buttons.length, JSON.stringify(buttons));
    }
  }
});

test("projectActions reads a summary that does not say as: not archived, and not to be deleted", () => {
  assert.deepEqual(projectActions({}), ["settings", "refresh", "export", "archive"]);
  assert.deepEqual(projectActions({ archived: null, can_delete: null }), ["settings", "refresh", "export", "archive"]);
});

test("projectActions reads the summary the server really sends", () => {
  const summary = {
    name: "dev", archived: false, created_at: "2026-10-13T06:21:00.000+00:00", images_dir: "dev/images",
    boxes_file: "dev/boxes.json", queue_file: "dev/splits.json", queue_order: ["test"], groups: ["test"],
    images_total: 3, images_done: 0, images_missing: 0, boxes_total: 3, boxes_resolved: 0, annotations: 0,
    last_activity: null, can_delete: true,
  };
  assert.deepEqual(projectActions(summary), ["settings", "refresh", "export", "archive", "delete"]);
  assert.deepEqual(projectActions({ ...summary, can_delete: false, archived: true }),
    ["settings", "refresh", "export", "unarchive"]);
});

test("the projects list has a button for every name that projectActions can give, and for no other", () => {
  // projects.js draws a card's buttons from `projectActions`, with one builder for each name in its `BUTTONS`. A name
  // with no builder would stop the list from drawing, and a builder that no name asks for is dead code. The screen
  // cannot be run here, so its source is read.
  const source = readFileSync(join(ADMIN_JS, "projects.js"), "utf8");
  const built = [...source.matchAll(/^ {4}(\w+): \(project\) =>/gm)].map((found) => found[1]);
  const named = new Set();
  for (const archived of [true, false]) {
    for (const can_delete of [true, false]) {
      for (const action of projectActions({ archived, can_delete })) named.add(action);
    }
  }

  assert.ok(built.length >= 6, `only ${built.length} builders were found: is the scan looking at the right lines?`);
  assert.deepEqual([...named].sort(), built.sort());
});

// --------------------------------------------------------------------------- exportBody

test("exportBody names the one field the server reads, include_unfinished", () => {
  assert.deepEqual(exportBody(true), { include_unfinished: true });
  assert.deepEqual(exportBody(false), { include_unfinished: false });
});

test("exportBody always sends a boolean: the server is strict, and 'yes' or 1 would be a 422", () => {
  // `false` for anything that is not true, and `true` only for true itself (a checkbox's `checked` is a boolean, but
  // a body is built from state that a bug could leave undefined, and a request that says nothing means no).
  for (const value of [undefined, null, 0, "", "no", NaN]) {
    assert.deepEqual(exportBody(value), { include_unfinished: false }, String(value));
  }
  for (const value of ["true", 1, "yes", [], {}]) {
    assert.deepEqual(exportBody(value), { include_unfinished: false }, `${JSON.stringify(value)} is not true`);
  }
  assert.deepEqual(exportBody(), { include_unfinished: false });
});

// --------------------------------------------------------------------------- formatBytes

test("formatBytes writes a size the way the Finder does: thousands, one decimal below 10", () => {
  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(1), "1 B");
  assert.equal(formatBytes(999), "999 B");
  assert.equal(formatBytes(1000), "1 KB");
  assert.equal(formatBytes(1536), "1.5 KB");
  assert.equal(formatBytes(12_345), "12 KB");
  assert.equal(formatBytes(2_500_000), "2.5 MB");
  assert.equal(formatBytes(48_000_000), "48 MB");
  assert.equal(formatBytes(3_100_000_000), "3.1 GB");
});

test("formatBytes does not write 1000 of a unit: it goes up to the next one", () => {
  assert.equal(formatBytes(999_999), "1 MB");
  assert.equal(formatBytes(999_500), "1 MB");
  assert.equal(formatBytes(999_400), "999 KB");
  assert.equal(formatBytes(999_999_999), "1 GB");
});

test("formatBytes says '—' for what is not a size", () => {
  for (const size of [-1, Number.NaN, Number.POSITIVE_INFINITY, null, undefined, "12", {}]) {
    assert.equal(formatBytes(size), "—", String(size));
  }
});

// --------------------------------------------------------------------------- backupKind

test("backupKind reads the kind from the file name's prefix", () => {
  assert.equal(backupKind("auto-20261012-181500Z.dump"), "auto");
  assert.equal(backupKind("manual-20261012-181500Z.dump"), "manual");
  assert.equal(backupKind("pre-restore-20261012-181500Z.dump"), "pre-restore");
  assert.equal(backupKind("manual-20261012-181500Z-2.dump"), "manual");      // a name taken gets -2, -3, ...
});

test("backupKind is null for a file that is no backup of ours", () => {
  for (const file of ["", "notes.txt", "auto-20261012-181500Z.json", "automatic-20261012-181500Z.dump",
    "restore-20261012-181500Z.dump", "pre-20261012-181500Z.dump", "backup-20261012-181500Z.dump",
    "x-20261012-181500Z.dump", "manual.dump", "auto-.dump", ".dump", null, undefined, 7]) {
    assert.equal(backupKind(file), null, String(file));
  }
});

// --------------------------------------------------------------------------- backupKindText

test("backupKindText names each kind of backup in both languages", () => {
  try {
    setLang("pt");
    assert.deepEqual(["auto", "manual", "pre-restore"].map(backupKindText), ["Automático", "Manual", "Antes de restaurar"]);
    setLang("en");
    assert.deepEqual(["auto", "manual", "pre-restore"].map(backupKindText), ["Automatic", "Manual", "Before a restore"]);
  } finally {
    setLang("pt");
  }
});

test("backupKindText shows a kind it does not know as it is, instead of a bare key", () => {
  assert.equal(backupKindText("weekly"), "weekly");
  assert.equal(backupKindText(undefined), "");
  assert.equal(backupKindText(null), "");
});

// --------------------------------------------------------------------------- adminErrorText

/** The sentence for an error as the server sends it, in `language`. */
function textFor(language, status, body) {
  setLang(language);
  const text = adminErrorText(new ApiError(status, body));
  setLang("pt");
  return text;
}

test("adminErrorText says what a code means for a project, where the expert's page means a label", () => {
  // `exists` and `in_use` are the labels' codes too, and errors.js has the labels' sentences for them.
  const exists = { error: "exists", message: "a project named 'dev' already exists" };
  const inUse = { error: "in_use", message: "the project has annotations or box decisions" };
  for (const [language, label] of [["pt", /etiqueta/i], ["en", /label/i]]) {
    assert.doesNotMatch(textFor(language, 409, exists), label, `${language}: exists`);
    assert.doesNotMatch(textFor(language, 409, inUse), label, `${language}: in_use`);
  }
  assert.match(textFor("pt", 409, exists), /projeto/i);
  assert.match(textFor("en", 409, exists), /project/i);
  assert.match(textFor("pt", 409, inUse), /anotações/i);
  assert.match(textFor("en", 409, inUse), /annotations/i);
});

test("adminErrorText has a sentence for each code of the admin API, in both languages", () => {
  const codes = ["project_problems", "invalid_path", "invalid_request", "unsupported_media_type", "network",
    "export_failed", "backup_failed", "server_running", "not_found"];
  for (const error of codes) {
    for (const language of ["pt", "en"]) {
      const text = textFor(language, error === "network" ? 0 : 422, { error, message: "details from the server" });
      assert.doesNotMatch(text, /\{/, `${language}: ${error} has a placeholder left`);
      assert.doesNotMatch(text, /^admin\./, `${language}: ${error} has no text`);
      assert.doesNotMatch(text, /^Algo deu errado|^Something went wrong/, `${language}: ${error} got the general sentence`);
    }
  }
});

test("adminErrorText carries the server's message where the sentence asks for it", () => {
  assert.match(textFor("pt", 422, { error: "invalid_path", message: "'x' leads outside" }), /'x' leads outside/);
  const invalid = { error: "invalid_request", message: "body.name: Field required" };
  assert.match(textFor("en", 422, invalid), /body\.name: Field required/);
});

test("adminErrorText tells a failed export with the system's own words, in both languages", () => {
  // The server's message ends with the reason the operating system gave, and never with a path.
  const failed = { error: "export_failed", message: "the export could not be written: Permission denied" };
  for (const language of ["pt", "en"]) {
    assert.match(textFor(language, 500, failed), /Permission denied/, language);
    assert.doesNotMatch(textFor(language, 500, failed), /Algo deu errado|Something went wrong/, language);
  }
  assert.match(textFor("pt", 500, failed), /exporta/i);
  assert.match(textFor("en", 500, failed), /export/i);
});

test("adminErrorText tells a failed backup with the tool's or the system's own words, in both languages", () => {
  // The server's message ends with the reason: what pg_dump said, or what the operating system said, with no path.
  for (const reason of ["pg_dump: error: connection to server at \"db\" failed", "Permission denied"]) {
    const failed = { error: "backup_failed", message: `the backup could not be made: ${reason}` };
    for (const language of ["pt", "en"]) {
      const text = textFor(language, 500, failed);
      assert.ok(text.includes(reason), `${language}: ${text}`);
      assert.doesNotMatch(text, /Algo deu errado|Something went wrong/, language);
    }
  }
  assert.match(textFor("pt", 500, { error: "backup_failed", message: "x" }), /backup/i);
  assert.match(textFor("en", 500, { error: "backup_failed", message: "x" }), /backup/i);
});

test("adminErrorText says what to do about a server that runs when a restore needs it stopped", () => {
  const running = { error: "server_running", message: "the server is running: stop it first" };
  for (const language of ["pt", "en"]) {
    assert.match(textFor(language, 409, running), /docker compose stop annotator/, language);
  }
});

test("adminErrorText says 'not found' with the server's own words about what was not found", () => {
  // `not_found` is the code of any file the admin asks for that is not there (an export, a backup), so the
  // sentence is general and the server's message says which: it is carried, and the general sentence is not used.
  const missing = { error: "not_found", message: "there is no export named 'x.json' among the exports of 'dev'" };
  for (const language of ["pt", "en"]) {
    const text = textFor(language, 404, missing);
    assert.match(text, /there is no export named 'x\.json'/, language);
    assert.doesNotMatch(text, /Algo deu errado|Something went wrong|^admin\./, language);
  }
  assert.match(textFor("pt", 404, missing), /encontrado/i);
  assert.match(textFor("en", 404, missing), /not found/i);
});

test("adminErrorText falls back to the page's own sentences for the other codes", () => {
  const wrong = { error: "wrong_passcode", message: "the passcode is wrong" };
  assert.equal(textFor("pt", 401, wrong), "Código de acesso incorreto.");
  assert.equal(textFor("en", 404, { error: "unknown_project", message: "no such project" }), "Project not found.");
  assert.match(textFor("en", 500, { error: "internal_error", message: "the server failed" }), /the server failed/);
});

// --------------------------------------------------------------------------- the writes of the admin page

/** The text of the `{...}` that holds the character at `index`: the options object of the call it is in. */
function braceAround(source, index) {
  let start = index;
  for (let open = 0; start > 0; start -= 1) {          // back to the "{" that nothing closes before `index`
    if (source[start - 1] === "}") open += 1;
    if (source[start - 1] === "{" && open-- === 0) break;
  }
  let end = index;
  for (let open = 0; end < source.length; end += 1) {  // and forward to the "}" that closes it
    if (source[end] === "{") open += 1;
    if (source[end] === "}" && open-- === 0) break;
  }
  return source.slice(start, end + 1);
}

test("every write that the admin page makes sends a JSON body, even an empty one (else the server says 415)", () => {
  // The server refuses an admin request that changes something and does not say it is JSON (spec 7.3), also one
  // that has nothing to say, such as a refresh or a delete: those pass `json: {}`. No Node test could notice a
  // screen that forgot, since screens draw into a page, so the code is read: every `method: "POST"` (or PUT, PATCH,
  // DELETE) in web/js/admin/ must have `json:` in the same options.
  const writes = /method:\s*["'](POST|PUT|PATCH|DELETE)["']/g;
  let seen = 0;
  const forgotten = [];
  for (const file of readdirSync(ADMIN_JS).filter((name) => name.endsWith(".js"))) {
    const source = readFileSync(join(ADMIN_JS, file), "utf8");
    for (const found of source.matchAll(writes)) {
      seen += 1;
      if (!/\bjson:/.test(braceAround(source, found.index))) forgotten.push(`${file}: ${found[0]}`);
    }
  }
  assert.ok(seen >= 6, `only ${seen} writes were found: is the scan looking in the right place?`);
  assert.deepEqual(forgotten, []);
});

test("the scan for writes tells a call with a JSON body from one without", () => {
  const good = 'api(path, { method: "DELETE", json: {}, signal });';
  const alsoGood = 'api(path, { json: { a: { b: 1 } }, signal, method: "PATCH" });';
  const bad = 'api(path, { method: "POST", signal });';
  assert.match(braceAround(good, good.indexOf("method")), /json:/);
  assert.match(braceAround(alsoGood, alsoGood.indexOf("method")), /json:/);
  assert.doesNotMatch(braceAround(bad, bad.indexOf("method")), /json:/);
});

// --------------------------------------------------------------------------- the screens

test("every screen of the admin page loads, so that every module it imports is there", async () => {
  // Their imports are checked when they are linked: a name that a module does not export is an error here, not
  // a blank page. (main.js is not loaded: it starts the page, and needs one.)
  for (const name of ["login", "projects", "new-project", "project", "actions"]) {
    const loaded = await import(`../../web/js/admin/${name}.js`);
    const screens = Object.values(loaded).filter((value) => typeof value === "function");
    assert.equal(screens.length >= 1, true, `${name}.js exports a screen`);
  }
});
