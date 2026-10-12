/**
 * main.js: starts the page and shows one screen at a time.
 *
 * The page is a single HTML file (index.html) with two empty places: the top bar and the screen.
 * This file fills them. Which screen is showing is decided by the hash of the web address
 * (routes.js), so the Back button of the browser works and a reload returns to the same screen.
 *
 * **A screen is a function** that receives a `ScreenContext` and draws into `context.root`:
 *
 *     export async function projectScreen({root, params, signal}) {
 *       const queue = await api(apiPath("projects", params.project, "queue"), {signal});
 *       root.replaceChildren(...);       // replaceChildren: root starts with "Loading..." in it
 *     }
 *
 * Three rules make the screens simple:
 *
 *  1. Every visit gets its own `root`. If the person leaves before a slow request is answered, the
 *     screen finishes drawing into an element that is no longer on the page, and nobody sees it.
 *  2. A screen need not catch the errors of its requests. If it throws, the router shows the
 *     message with a "Try again" button. (A 401 is left alone: the login is already on its way.)
 *  3. Whatever a screen starts (a timer, a listener on `window`) it stops with `onLeave(fn)`, and
 *     its requests stop by themselves when they are given `signal`.
 *
 * **The session.** `api()` sends the event "auth-required" when the server answers 401, from any
 * screen; the answer here is to go to the login, which comes back to where the person was.
 *
 * **The language.** The PT / EN buttons in the top bar change it. Screens write their texts when
 * they are drawn, so the current screen is simply drawn again. The image screen is the exception:
 * drawing it again would throw away the picture, the zoom and, in time, a drawing in progress, so
 * the buttons are hidden while it is showing (`body[data-screen="image"]` in app.css).
 */

import { isUnauthorized } from "./api.js";
import { errorText } from "./errors.js";
import { getLang, setLang, t } from "./i18n.js";
import { imageScreen } from "./image-screen.js";
import { labelsScreen } from "./labels-screen.js";
import { loginScreen } from "./login-screen.js";
import { projectScreen } from "./project-screen.js";
import { projectsScreen } from "./projects-screen.js";
import { reviewScreen } from "./review-screen.js";
import { hashFor, navigate, parseHash, returnTarget } from "./routes.js";
import { el } from "./ui.js";

/**
 * What a screen is given.
 *
 * @typedef {object} ScreenContext
 * @property {HTMLElement} root where to draw. Its content to begin with is "Loading...".
 * @property {Record<string, string>} params the names in the address: {project} or {project, image}
 * @property {Record<string, string>} query what follows "?" in the address
 * @property {AbortSignal} signal fires when the person leaves the screen; give it to `api()`
 * @property {(cleanup: () => void) => void} onLeave runs `cleanup` once, when the person leaves
 *   (the cleanups run last-registered first; one that throws is logged and the others still run)
 */

/** The languages of the PT / EN buttons, with the code that goes in <html lang> for each. */
const LANGUAGES = [
  { code: "pt", short: "PT", name: "Português", htmlLang: "pt-BR" },
  { code: "en", short: "EN", name: "English", htmlLang: "en" },
];

/** Screen name (see routes.js) -> the function that draws it. */
const SCREENS = {
  login: loginScreen,
  projects: projectsScreen,
  project: projectScreen,
  review: reviewScreen,
  labels: labelsScreen,
  image: imageScreen,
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
  document.title = t("app.title");

  topbar.replaceChildren(
    el("a", { class: "app-title", href: hashFor.projects() }, t("app.title")),
    el("div", { class: "lang-switch", role: "group", "aria-label": t("lang.label") },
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

  const route = parseHash(location.hash);
  if (route === null) {
    navigate(hashFor.projects(), { replace: true });      // an address that is none of ours
    return;
  }

  const controller = new AbortController();
  const cleanups = [];
  leaveScreen = () => {
    controller.abort();
    for (const cleanup of cleanups.splice(0).reverse()) {
      try {
        cleanup();
      } catch (error) {
        // A cleanup that fails (taking a listener off a canvas that is gone) must not stop the ones
        // after it, nor the person from leaving: this runs at the start of showing the next screen.
        console.error("A screen could not clean up after itself:", error);
      }
    }
  };

  const root = el("div", { class: "screen" },
    el("p", { class: "loading", role: "status" }, t("common.loading")));
  screenHost.replaceChildren(root);
  document.body.dataset.screen = route.name;      // lets the CSS dress each screen differently

  /** @type {ScreenContext} */
  const context = {
    root,
    params: route.params,
    query: route.query,
    signal: controller.signal,
    onLeave: (cleanup) => cleanups.push(cleanup),
  };
  try {
    await SCREENS[route.name](context);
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
      el("h1", {}, t("problem.load")),
      el("p", { class: "error", role: "alert" }, errorText(error)),
      el("div", { class: "actions" },
        el("button", { class: "btn btn-primary", type: "button", onclick: () => render() },
          t("common.retry")),
        el("a", { class: "btn", href: hashFor.projects() }, t("projects.title")))));
}

// --------------------------------------------------------------------------- the session

/** The server said 401 to something: go to the login, and come back to this address afterwards. */
function goToLogin() {
  if (parseHash(location.hash)?.name === "login") return;      // several requests can fail together
  const comeBack = returnTarget(location.hash);      // null for an address that is not a screen
  navigate(hashFor.login(comeBack === hashFor.projects() ? null : comeBack), { replace: true });
}

// --------------------------------------------------------------------------- start

window.addEventListener("hashchange", () => {
  window.scrollTo(0, 0);
  render();
});
window.addEventListener("auth-required", goToLogin);

renderTopbar();
render();
