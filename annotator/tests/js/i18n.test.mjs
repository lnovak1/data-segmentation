/**
 * Tests for web/js/i18n.js: the texts of the page in Portuguese and English.
 *
 * What they guard: the two languages must stay in step (a text that exists in only one would show
 * as a bare key like "login.title" on the iPad), `t()` must fill in the {placeholders}, and the
 * language must be remembered. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { STRINGS, formatDateTime, getLang, hasKey, setLang, t } from "../../web/js/i18n.js";
import { fakeStorage, setGlobal } from "./helpers.mjs";

const WEB_JS = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "web", "js");
const WEB_JS_ADMIN = join(WEB_JS, "admin");

/** The names of the {placeholders} in a text, sorted: "{done} of {total}" -> ["done", "total"]. */
const placeholdersOf = (text) => [...text.matchAll(/\{(\w+)\}/g)].map((found) => found[1]).sort();

// --------------------------------------------------------------------------- the two languages

test("every key of pt exists in en, and every key of en exists in pt", () => {
  const missingInEnglish = Object.keys(STRINGS.pt).filter((key) => !(key in STRINGS.en));
  const missingInPortuguese = Object.keys(STRINGS.en).filter((key) => !(key in STRINGS.pt));
  assert.deepEqual(missingInEnglish, [], "keys that pt has and en lacks");
  assert.deepEqual(missingInPortuguese, [], "keys that en has and pt lacks");
});

test("no text is empty", () => {
  for (const language of ["pt", "en"]) {
    for (const [key, text] of Object.entries(STRINGS[language])) {
      assert.equal(typeof text, "string", `${language}:${key} is not a string`);
      assert.ok(text.trim().length > 0, `${language}:${key} is empty`);
    }
  }
});

test("both languages use the same {placeholders} in each text", () => {
  for (const key of Object.keys(STRINGS.pt)) {
    assert.deepEqual(
      placeholdersOf(STRINGS.en[key] ?? ""),
      placeholdersOf(STRINGS.pt[key]),
      `${key}: pt and en must ask for the same values`,
    );
  }
});

test("the instructions have the text about the lesion boundary, still to be agreed", () => {
  // The text is filled in later (Task 11); until then it must exist, in both languages, and say so.
  assert.ok(STRINGS.pt["instructions.boundary"]);
  assert.ok(STRINGS.en["instructions.boundary"]);
});

test("the help of the backups says when the automatic ones are made and what to do each day, in both languages", () => {
  // Ruling R35: the stack is always on, so the server backs up when it starts and every 24 hours while it runs; the
  // working day ends with "Back up now" and a copy of the backups/ folder to another disk.
  assert.match(STRINGS.pt["admin.backups.help"], /quando inicia e a cada 24 horas/);
  assert.match(STRINGS.en["admin.backups.help"], /when it starts and every 24 hours/);
  assert.ok(STRINGS.pt["admin.backups.help"].includes(`“${STRINGS.pt["admin.backups.button"]}”`));
  assert.ok(STRINGS.en["admin.backups.help"].includes(`“${STRINGS.en["admin.backups.button"]}”`));
});

// --------------------------------------------------------------------------- t()

test("t fills in both values of progress.images, in both languages", () => {
  for (const language of ["pt", "en"]) {
    setLang(language);
    const text = t("progress.images", { done: 3, total: 9 });
    assert.ok(text.includes("3"), `${language}: ${text} lacks the done count`);
    assert.ok(text.includes("9"), `${language}: ${text} lacks the total`);
    assert.ok(!text.includes("{"), `${language}: ${text} still has a placeholder`);
  }
});

test("t answers in the current language", () => {
  setLang("pt");
  const portuguese = t("login.submit");
  setLang("en");
  const english = t("login.submit");
  assert.equal(portuguese, STRINGS.pt["login.submit"]);
  assert.equal(english, STRINGS.en["login.submit"]);
  assert.notEqual(portuguese, english);
  setLang("pt");
});

test("t shows the key itself for a text that does not exist, so the gap is visible", () => {
  setLang("pt");
  assert.equal(t("no.such.key"), "no.such.key");
  assert.equal(hasKey("no.such.key"), false);
  assert.equal(hasKey("login.submit"), true);
});

test("t leaves a placeholder in place when its value is not given", () => {
  setLang("pt");
  assert.ok(t("progress.images", { done: 3 }).includes("{total}"));
  assert.ok(t("progress.images").includes("{done}"));
});

test("t does not read placeholders from the values it was given", () => {
  setLang("pt");
  // a value that looks like a placeholder is text, not a second round of substitution
  assert.ok(t("projects.hello", { name: "{x}" }).includes("{x}"));
});

test("t counts 0 as a value", () => {
  setLang("pt");
  assert.ok(t("progress.images", { done: 0, total: 0 }).startsWith("0 / 0"));
});

// --------------------------------------------------------------------------- the language

test("setLang switches the language and returns the one in use", () => {
  assert.equal(setLang("en"), "en");
  assert.equal(getLang(), "en");
  assert.equal(setLang("pt"), "pt");
  assert.equal(getLang(), "pt");
});

test("setLang ignores a language that has no texts", () => {
  setLang("pt");
  assert.equal(setLang("fr"), "pt");
  assert.equal(setLang("constructor"), "pt");     // a name every object has must not slip through
  assert.equal(getLang(), "pt");
});

// The language is read from localStorage the first time it is asked for, so these tests load a
// fresh copy of the module each (the ?name in the address makes it a different module).

test("the language is Portuguese until one is chosen", async (context) => {
  context.after(setGlobal("localStorage", fakeStorage()));
  const fresh = await import("../../web/js/i18n.js?default-language");
  assert.equal(fresh.getLang(), "pt");
});

test("the chosen language is saved in localStorage under annotator-lang", async (context) => {
  const storage = fakeStorage();
  context.after(setGlobal("localStorage", storage));
  const fresh = await import("../../web/js/i18n.js?save-language");
  fresh.setLang("en");
  assert.equal(storage.data.get("annotator-lang"), "en");
});

test("the saved language is used the next time the page opens", async (context) => {
  context.after(setGlobal("localStorage", fakeStorage({ "annotator-lang": "en" })));
  const fresh = await import("../../web/js/i18n.js?saved-language");
  assert.equal(fresh.getLang(), "en");
});

test("a saved language that does not exist is ignored", async (context) => {
  context.after(setGlobal("localStorage", fakeStorage({ "annotator-lang": "klingon" })));
  const fresh = await import("../../web/js/i18n.js?unknown-language");
  assert.equal(fresh.getLang(), "pt");
});

test("the module can be loaded and used where there is no localStorage (as here, in Node)", async () => {
  const fresh = await import("../../web/js/i18n.js?no-storage");
  assert.doesNotThrow(() => fresh.setLang("en"));
  assert.equal(fresh.getLang(), "en");
});

// --------------------------------------------------------------------------- dates

test("formatDateTime writes a date the person can read, and hands back what it cannot read", () => {
  setLang("pt");
  assert.match(formatDateTime("2026-10-11T14:03:22.123+00:00"), /2026/);
  assert.equal(formatDateTime("not a date"), "not a date");
  assert.equal(formatDateTime(null), "");
});

// --------------------------------------------------------------------------- the code uses real keys

test("every text asked for with t(\"...\") in the code exists", () => {
  // A misspelled key is not an error at run time: the page just shows the key. So read the code: the files of
  // the iPad's page (web/js/) and those of the admin's (web/js/admin/).
  const asked = /\bt\(\s*(["'])([\w.]+)\1/g;
  const unknown = [];
  for (const [folder, prefix] of [[WEB_JS, ""], [WEB_JS_ADMIN, "admin/"]]) {
    for (const file of readdirSync(folder).filter((name) => name.endsWith(".js"))) {
      if (file === "i18n.js") continue;                     // its comments quote examples
      const source = readFileSync(join(folder, file), "utf8");
      for (const found of source.matchAll(asked)) {
        if (!(found[2] in STRINGS.pt)) unknown.push(`${prefix}${file}: ${found[2]}`);
      }
    }
  }
  assert.deepEqual(unknown, []);
});

test("the admin's files are among those that are read (a folder that is not there would pass for nothing)", () => {
  const files = readdirSync(WEB_JS_ADMIN).filter((name) => name.endsWith(".js"));
  assert.ok(files.includes("main.js") && files.includes("logic.js"), files.join(", "));
  // ... and they do ask for texts, all of them admin.* ones (the shared ones, "common.back" and the like, are
  // used with the same t("...") and are not excluded: the point is only that some are found).
  const asked = /\bt\(\s*(["'])(admin\.[\w.]+)\1/g;
  const found = files.flatMap((file) => [...readFileSync(join(WEB_JS_ADMIN, file), "utf8").matchAll(asked)]);
  assert.ok(found.length > 20, `only ${found.length} admin texts are asked for`);
});
