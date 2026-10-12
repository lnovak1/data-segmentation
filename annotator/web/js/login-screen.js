/**
 * login-screen.js: the name of the annotator and the passcode.
 *
 * `POST /api/login {passcode, annotator}` answers 200 with the session cookie (the browser keeps it
 * and sends it from then on), or:
 *
 *   401 wrong passcode (the server makes a wrong guess wait a second before it answers);
 *   422 a blank name;
 *   429 too many people logging in at once ("wait a moment and try again").
 *
 * The name is remembered (localStorage), so after the first time only the passcode is asked for.
 * After a good login the page goes to the screen the person came from (`?next=` in the address,
 * see routes.js) or else to the project picker.
 */

import { LOGIN_PATH, api } from "./api.js";
import { errorText } from "./errors.js";
import { t } from "./i18n.js";
import { hashFor, navigate, returnTarget } from "./routes.js";
import { NAME_KEY, rememberedName, save } from "./storage.js";
import { el } from "./ui.js";

/**
 * What has been typed so far. It lives outside the screen because changing the language draws
 * the screen again, and a person halfway through typing must not find the fields empty.
 */
const draft = { name: null, passcode: "" };

/** @param {import("./main.js").ScreenContext} context */
export function loginScreen({ root, query, signal }) {
  const nameField = el("input", {
    name: "annotator",
    type: "text",
    autocomplete: "username",
    autocapitalize: "words",
    autocorrect: "off",
    spellcheck: "false",
    enterkeyhint: "next",
    maxlength: 80,           // the longest name the server accepts
    oninput: () => { draft.name = nameField.value; },
  });
  const passcodeField = el("input", {
    name: "passcode",
    type: "password",
    autocomplete: "current-password",
    autocapitalize: "none",
    autocorrect: "off",
    spellcheck: "false",
    enterkeyhint: "go",
    oninput: () => { draft.passcode = passcodeField.value; },
  });
  nameField.value = draft.name ?? rememberedName();
  passcodeField.value = draft.passcode;

  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const submit = el("button", { class: "btn btn-primary btn-block", type: "submit" }, t("login.submit"));

  /** Show a message under the form, and put the cursor where the person has to fix something. */
  function showProblem(text, field) {
    problem.textContent = text;
    problem.hidden = false;
    field?.focus();
  }

  /** While the server is being asked, the button cannot be pressed again. */
  function setBusy(busy) {
    submit.disabled = busy;
    submit.textContent = busy ? t("login.checking") : t("login.submit");
  }

  async function logIn(event) {
    event.preventDefault();           // the form is sent by this code, not by the browser
    problem.hidden = true;
    const annotator = nameField.value.trim();
    if (!annotator) return showProblem(t("error.invalid_annotator"), nameField);
    if (!passcodeField.value.trim()) return showProblem(t("login.needPasscode"), passcodeField);

    setBusy(true);
    try {
      const answer = await api(LOGIN_PATH, {
        method: "POST",
        json: { passcode: passcodeField.value, annotator },
        signal,
      });
      save(NAME_KEY, answer.annotator);      // the name as the server tidied it
      draft.name = null;
      draft.passcode = "";
      navigate(returnTarget(query.next) ?? hashFor.projects(), { replace: true });
    } catch (error) {
      if (error?.name === "AbortError") return;      // the person left this screen meanwhile
      setBusy(false);
      const wrongPasscode = error?.status === 401;
      if (wrongPasscode) {
        passcodeField.value = "";
        draft.passcode = "";
      }
      showProblem(errorText(error), wrongPasscode ? passcodeField : null);
    }
  }

  root.replaceChildren(
    el("div", { class: "page page-narrow" },
      el("form", { class: "card", novalidate: true, onsubmit: logIn },
        el("h1", {}, t("login.title")),
        el("p", { class: "muted" }, t("login.intro")),
        el("label", { class: "field" }, el("span", {}, t("login.name")), nameField),
        el("label", { class: "field" }, el("span", {}, t("login.passcode")), passcodeField),
        problem,
        submit)));

  (nameField.value ? passcodeField : nameField).focus();
}
