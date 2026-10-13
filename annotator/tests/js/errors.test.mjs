/**
 * Tests for web/js/errors.js: what the person reads when a request to the server fails.
 *
 * The server's errors are JSON with a short `error` code (see annotator/annotator/interfaces/web/errors.py).
 * The page has its own sentence for the codes it knows, in the language of the person, and a plain one for
 * the rest. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { ApiError } from "../../web/js/api.js";
import { errorText } from "../../web/js/errors.js";
import { setLang } from "../../web/js/i18n.js";

/** The text for an error as the server sends it, in `language`. */
function textFor(language, status, body) {
  setLang(language);
  const text = errorText(new ApiError(status, body));
  setLang("pt");
  return text;
}

test("too many logins at once (429) asks the person to wait a moment", () => {
  const body = { error: "too_many_attempts", message: "too many login attempts", retry_after: 1 };
  assert.match(textFor("pt", 429, body).toLowerCase(), /aguarde um momento e tente novamente/);
  assert.match(textFor("en", 429, body).toLowerCase(), /wait a moment and try again/);
});

test("a wrong passcode (401) says so, in both languages", () => {
  const body = { error: "wrong_passcode", message: "the passcode is wrong" };
  assert.match(textFor("pt", 401, body), /incorreto/);
  assert.match(textFor("en", 401, body), /[Ww]rong passcode/);
});

test("a blank name (422) asks for the name", () => {
  const body = { error: "invalid_annotator", message: "the name must have 1 to 80 characters" };
  assert.match(textFor("pt", 422, body), /nome/);
  assert.match(textFor("en", 422, body), /name/);
});

test("no answer from the server (status 0) points at the connection", () => {
  const body = { error: "network", message: "Failed to fetch" };
  assert.match(textFor("pt", 0, body), /conexão|Wi-Fi/);
  assert.match(textFor("en", 0, body), /Wi-Fi/);
});

test("a broken project's message is shown to the person who has to mend it", () => {
  const body = { error: "project_broken", message: "images_dir does not exist: /nowhere" };
  assert.match(textFor("pt", 404, body), /images_dir does not exist: \/nowhere/);
});

test("an image that is not there (404) is said in the person's language, not in the server's", () => {
  const body = { error: "unknown_image", message: "there is no image with the id 'x' in the project" };
  assert.equal(textFor("pt", 404, body), "Imagem não encontrada neste projeto.");
  assert.equal(textFor("en", 404, body), "Image not found in this project.");
});

test("an image that cannot be used says why, whichever way it cannot (422 and a missing file)", () => {
  for (const [code, pt, en] of [
    ["unreadable_image", /ler esta imagem/, /cannot be read/],
    ["unsupported_image", /não é aceito/, /not supported/],
    ["file_missing", /Falta um arquivo/, /file of the project is missing/],
  ]) {
    const body = { error: code, message: "details from the server" };
    assert.match(textFor("pt", 422, body), pt, code);
    assert.match(textFor("pt", 422, body), /details from the server/, code);
    assert.match(textFor("en", 422, body), en, code);
    assert.match(textFor("en", 422, body), /details from the server/, code);
  }
});

test("a code the page has no sentence for gets the generic one, with the server's message", () => {
  const body = { error: "something_new", message: "the server says this" };
  assert.match(textFor("pt", 500, body), /the server says this/);
  assert.doesNotMatch(textFor("pt", 500, body), /\{/);
});

test("an error that is no ApiError (a bug in the page) is still told, not thrown again", () => {
  setLang("pt");
  assert.match(errorText(new TypeError("x is undefined")), /x is undefined/);
  assert.equal(typeof errorText(undefined), "string");
  assert.equal(typeof errorText("just a string"), "string");
});

test("an error with no message at all falls back to the status", () => {
  const text = textFor("en", 503, { error: "http_error" });
  assert.match(text, /503/);
});
