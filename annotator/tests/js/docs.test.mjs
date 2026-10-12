/**
 * Tests for docs/guia_especialista.md: the expert guide must speak the app's own words.
 *
 * The expert is told "tap **Concluir**", and if a button is renamed in web/js/i18n.js without the
 * guide being told, he looks for a button that is not there. So every text of the app that the
 * guide names is checked against i18n.js, in the language of its part of the guide (Portuguese
 * first, then English), and the sentence about the lesion boundary, which is still to be agreed,
 * has to be the same in the guide and in the app: whoever writes the agreed definition must change
 * both, and this test says so if only one was changed.
 *
 * (That the commands of the documents exist, and that their links and figures are there, is
 * checked in Python: tests/test_docs.py.)
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { STRINGS } from "../../web/js/i18n.js";

const GUIDE = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "docs", "guia_especialista.md");
const guide = readFileSync(GUIDE, "utf8");

// The guide is two parts in one file: Portuguese, then (from the heading "# Expert guide") English.
const cut = guide.search(/^# Expert guide/m);
const PARTS = { pt: guide.slice(0, cut), en: guide.slice(cut) };

/**
 * The texts of the app that the guide names, by key. A text that is written whole is named in bold
 * (**Concluir**); one with a {placeholder} in it ("Revisão ({count})") is named by what comes before
 * the placeholder.
 */
const NAMED = [
  "login.passcode", "login.submit", "projects.title", "project.continue", "instructions.title",
  "draw.start", "draw.finish", "picker.save",
  "draw.brush", "draw.lasso", "draw.eraser", "draw.size", "draw.undo", "draw.redo", "draw.cancel",
  "draw.discardQuestion", "draw.discard", "draw.keepDrawing",
  "picker.newLabel", "picker.create", "picker.didYouMean", "picker.useExisting", "picker.createAnyway",
  "picker.unsure", "common.back", "labels.title",
  "panel.title", "panel.unsure", "panel.added", "panel.edit", "panel.relabel", "panel.hide", "panel.show",
  "panel.link", "panel.delete", "panel.noBox",
  "image.nextBox", "image.prevBox", "image.hideBoxes", "image.showBoxes",
  "box.wrong", "box.reasonHealthy", "box.reasonRestoration", "box.reasonArtefact", "box.reasonOther", "box.clear",
  "image.done", "image.skip", "image.adjustments", "image.brightness", "image.contrast", "image.gamma",
  "image.invert", "image.resetAdjustments", "image.statusDone", "project.review",
  "draft.question", "draft.restore", "draft.discard",
  "error.version_conflict", "image.saveFailed", "error.network", "project.allDoneNotice",
];

/** What the guide has to contain for a text: the whole text in bold, or the part before a placeholder. */
function expectedInGuide(text) {
  const start = text.indexOf("{");
  if (start === -1) return `**${text}**`;
  return text.slice(0, start).replace(/[\s(]+$/, "");
}

test("the guide has a Portuguese part and then an English part", () => {
  assert.ok(cut > 0, "the heading '# Expert guide' is missing, or it comes first");
  assert.match(PARTS.pt, /^# Anotador de imagens/m);
  assert.match(PARTS.en, /^# Expert guide \(English\)/m);
});

for (const language of ["pt", "en"]) {
  test(`every text of the app named in the ${language === "pt" ? "Portuguese" : "English"} guide is the app's own`, () => {
    const missing = [];
    for (const key of NAMED) {
      const wanted = expectedInGuide(STRINGS[language][key]);
      if (!PARTS[language].includes(wanted)) missing.push(`${key}: ${wanted}`);
    }
    assert.deepEqual(missing, [], `the guide (${language}) does not say these as the app does`);
  });

  test(`the ${language === "pt" ? "Portuguese" : "English"} guide has the lesion boundary section with the app's sentence`, () => {
    const title = STRINGS[language]["instructions.boundaryTitle"];
    const sentence = STRINGS[language]["instructions.boundary"];
    assert.ok(PARTS[language].includes(`## ${title}\n`), `no section "## ${title}"`);
    assert.ok(PARTS[language].includes(`> ${sentence}`),
      `the guide's boundary text differs from instructions.boundary in web/js/i18n.js: ${sentence}`);
  });
}

test("every key named above exists in both languages", () => {
  for (const key of NAMED) {
    assert.ok(typeof STRINGS.pt[key] === "string", `pt lacks ${key}`);
    assert.ok(typeof STRINGS.en[key] === "string", `en lacks ${key}`);
  }
});
