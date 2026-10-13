/**
 * main.js (admin): starts the admin page and shows one screen at a time.
 *
 * The page is a single HTML file (web/admin/index.html, served at /admin/) with two empty places: the top bar and the
 * screen. This file fills them. It is the iPad's main.js (web/js/main.js) for the other person: the same three rules,
 * the same session, the same two languages. Which screen is showing is decided by the hash of the web address
 * (logic.js: `parseAdminHash`), so the Back button of the browser works and a reload returns to the same screen.
 *
 * **A screen is a function** that receives a `ScreenContext` and draws into `context.root`:
 *
 *     export async function projectsScreen({root, params, signal}) {
 *       const projects = await api(apiPath("admin", "projects"), {signal});
 *       root.replaceChildren(...);       // replaceChildren: root starts with "Loading..." in it
 *     }
 *
 * Three rules make the screens simple:
 *
 *  1. Every visit gets its own `root`. If the admin leaves before a slow request is answered, the screen finishes
 *     drawing into an element that is no longer on the page, and nobody sees it.
 *  2. A screen need not catch the errors of its requests. If it throws, the router shows the message with a
 *     "Try again" button. (A 401 is left alone: the login is already on its way.)
 *  3. Whatever a screen starts (a timer, a listener on `window`) it stops with `onLeave(fn)`, and its requests stop
 *     by themselves when they are given `signal`.
 *
 * **The session.** `api()` sends the event "auth-required" when the server answers 401 to a request, from any
 * screen: the admin's session lasts 12 hours and ends whatever he is doing. The answer here is to go to the login,
 * with the address he was at in `next`, so that he comes back to it.
 *
 * **The language.** The PT / EN buttons in the top bar change it. Screens write their texts when they are drawn, so
 * the current screen is simply drawn again. (The form of a new project keeps what has been typed: new-project.js.)
 *
 * The top bar is the iPad page's, and so is app.css; the admin page is the same app, seen from a computer.
 */

import { isUnauthorized } from "../api.js";
import { getLang, setLang, t } from "../i18n.js";
import { navigate } from "../routes.js";
import { el } from "../ui.js";
import { adminErrorText, adminHashFor, parseAdminHash } from "./logic.js";
import { loginScreen } from "./login.js";
import { newProjectScreen } from "./new-project.js";
import { projectScreen } from "./project.js";
import { projectsScreen } from "./projects.js";

/**
 * What a screen is given.
 *
 * @typedef {object} ScreenContext
 * @property {HTMLElement} root where to draw. Its content to begin with is "Loading...".
 * @property {Record<string, string>} params what the address says: {name} of a project, or {next} of the login
 * @property {AbortSignal} signal fires when the admin leaves the screen; give it to `api()`
 * @property {(cleanup: () => void) => void} onLeave runs `cleanup` once, when the admin leaves
 *   (the cleanups run last-registered first; one that throws is logged and the others still run)
 */

/** The languages of the PT / EN buttons, with the code that goes in <html lang> for each (as in web/js/main.js). */
const LANGUAGES = [
  { code: "pt", short: "PT", name: "Português", htmlLang: "pt-BR" },
  { code: "en", short: "EN", name: "English", htmlLang: "en" },
];

/** Screen name (logic.js) -> the function that draws it. */
const SCREENS = {
  login: loginScreen,
  projects: projectsScreen,
  new: newProjectScreen,
  project: projectScreen,
};

const topbar = document.getElementById("topbar");
const screenHost = document.getElementById("screen");

/** Stops the screen that is showing: cancels its requests, runs its `onLeave` functions. */
let leaveScreen = () => {};

// --------------------------------------------------------------------------- the top bar

/** Draw the top bar again (the title, and which language button is pressed), in the current language. */
function renderTopbar() {
  const current = LANGUAGES.find((language) => language.code === getLang());
  document.documentElement.lang = current.htmlLang;
  document.title = t("admin.title");

  topbar.replaceChildren(
    el("a", { class: "app-title", href: adminHashFor.projects() }, t("admin.title")),
    el("div", { class: "lang-switch", role: "group", "aria-label": t("admin.lang.label") },
      LANGUAGES.map((language) =>
        el("button", {
          type: "button",
          lang: language.htmlLang,
          "aria-label": language.name,
          "aria-pressed": String(language.code === current.code),
          onclick: () => chooseLanguage(language.code),
        }, language.short))));
}

function chooseLanguage(code) {
  setLang(code);
  renderTopbar();
  render();         // draw the current screen again, now in the new language
}

// --------------------------------------------------------------------------- showing a screen

/** Show the screen that the address asks for. */
async function render() {
  leaveScreen();

  const route = parseAdminHash(location.hash);
  const controller = new AbortController();
  const cleanups = [];
  leaveScreen = () => {
    controller.abort();
    for (const cleanup of cleanups.splice(0).reverse()) {
      try {
        cleanup();
      } catch (error) {
        // A cleanup that fails must not stop the ones after it, nor the admin from leaving: this runs at the
        // start of showing the next screen.
        console.error("A screen could not clean up after itself:", error);
      }
    }
  };

  const root = el("div", { class: "screen" },
    el("p", { class: "loading", role: "status" }, t("admin.loading")));
  screenHost.replaceChildren(root);

  /** @type {ScreenContext} */
  const context = {
    root,
    params: route.params,
    signal: controller.signal,
    onLeave: (cleanup) => cleanups.push(cleanup),
  };
  try {
    await SCREENS[route.screen](context);
  } catch (error) {
    if (controller.signal.aborted || isUnauthorized(error)) return;      // see rule 2 above
    if (error?.name !== "ApiError") console.error(error);      // a bug in the page: leave a trace
    showProblem(root, error);
  }
}

/** A screen that could not be drawn: what went wrong, and a way to try again or to go home. */
function showProblem(root, error) {
  root.replaceChildren(
    el("div", { class: "page page-narrow" },
      el("h1", {}, t("admin.loadFailed")),
      el("p", { class: "error", role: "alert" }, adminErrorText(error)),
      el("div", { class: "actions" },
        el("button", { class: "btn btn-primary", type: "button", onclick: () => render() }, t("admin.retry")),
        el("a", { class: "btn", href: adminHashFor.projects() }, t("admin.projects.title")))));
}

// --------------------------------------------------------------------------- the session

/** The server said 401 to something: go to the login, and come back to this address afterwards. */
function goToLogin() {
  const here = parseAdminHash(location.hash);
  if (here.screen === "login") return;      // several requests can fail together
  // The list is where the login goes anyway, so it needs no `next`.
  navigate(adminHashFor.login(here.screen === "projects" ? null : location.hash), { replace: true });
}

// --------------------------------------------------------------------------- start

window.addEventListener("hashchange", () => {
  window.scrollTo(0, 0);
  render();
});
window.addEventListener("auth-required", goToLogin);

renderTopbar();
render();
