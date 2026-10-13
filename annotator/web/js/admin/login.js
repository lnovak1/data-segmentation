/**
 * login.js: the admin's login. The passcode, and nothing else: the admin has no name to type.
 *
 * `POST /api/admin/login {passcode}` answers 200 with the admin's session cookie (the browser keeps it and sends
 * it from then on), or:
 *
 *   401 wrong passcode (the server makes a wrong guess wait a second before it answers);
 *   429 too many logins at once ("wait a moment and try again").
 *
 * The session lasts 12 hours and is never renewed: after that, the first request of any screen is answered 401,
 * and main.js shows this screen, with `next` in the address saying where the admin was (see logic.js). After a
 * good login the page goes there, or else to the projects list.
 *
 * The passcode is the admin's ANNOTATOR_ADMIN_PASSCODE, in the .env file of the stack (not the expert's).
 */

import { ADMIN_LOGIN_PATH, api } from "../api.js";
import { t } from "../i18n.js";
import { navigate } from "../routes.js";
import { el } from "../ui.js";
import { adminErrorText, adminHashFor } from "./logic.js";

/**
 * What has been typed so far. It lives outside the screen because changing the language draws the screen
 * again, and a person halfway through typing must not find the field empty.
 */
const draft = { passcode: "" };

/** @param {{root: HTMLElement, params: Record<string, string>, signal: AbortSignal}} context */
export function loginScreen({ root, params, signal }) {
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
  passcodeField.value = draft.passcode;

  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const submit = el("button", { class: "btn btn-primary btn-block", type: "submit" }, t("admin.login.submit"));

  /** Show a message under the form, and put the cursor back in the field. */
  function showProblem(text) {
    problem.textContent = text;
    problem.hidden = false;
    passcodeField.focus();
  }

  /** While the server is being asked, the button cannot be pressed again. */
  function setBusy(busy) {
    submit.disabled = busy;
    submit.textContent = busy ? t("admin.login.checking") : t("admin.login.submit");
  }

  async function logIn(event) {
    event.preventDefault();           // the form is sent by this code, not by the browser
    problem.hidden = true;
    if (!passcodeField.value.trim()) return showProblem(t("admin.login.needPasscode"));

    setBusy(true);
    try {
      await api(ADMIN_LOGIN_PATH, { method: "POST", json: { passcode: passcodeField.value }, signal });
      draft.passcode = "";
      navigate(params.next ?? adminHashFor.projects(), { replace: true });
    } catch (error) {
      if (error?.name === "AbortError") return;      // the person left this screen meanwhile
      setBusy(false);
      if (error?.status === 401) {
        passcodeField.value = "";
        draft.passcode = "";
      }
      showProblem(adminErrorText(error));
    }
  }

  root.replaceChildren(
    el("div", { class: "page page-narrow" },
      el("form", { class: "card", novalidate: true, onsubmit: logIn },
        el("h1", {}, t("admin.login.title")),
        el("p", { class: "muted" }, t("admin.login.intro")),
        el("label", { class: "field" }, el("span", {}, t("admin.login.passcode")), passcodeField),
        problem,
        submit)));

  passcodeField.focus();
}
