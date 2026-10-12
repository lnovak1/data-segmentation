/**
 * ui.js: building the page from JavaScript, and the few pieces that several screens share.
 *
 * **`el` builds an element** and is the only way the screens put anything on the page. Texts that
 * come from the server (a project's name, an error message, an image's id) are given to `el` as
 * children, which become text nodes: the browser shows them as they are and never reads them as
 * HTML. Writing them into `innerHTML` instead would let a project called `<img onerror=...>` run
 * a script. So the rule of this page is: no `innerHTML`, always `el`.
 *
 *     el("a", {class: "btn", href: "#/p/dev"}, "Open ", el("strong", {}, "dev"))
 *
 * **`showSheet` asks a question** in a sheet over the screen, with a button for each answer.
 * `sheetFrame` is the sheet itself, empty, for a sheet with more in it (the label picker).
 *
 * This module is for the browser: it needs `document`, but only when `el` is called.
 */

import { t } from "./i18n.js";

/**
 * Make an element.
 *
 * @param {string} tag for example "div" or "button"
 * @param {Record<string, unknown>} [attrs] attributes. `class` is the CSS class; a name that
 *   starts with "on" and a function as its value is an event listener (`onclick`, `onsubmit`);
 *   `true` is an attribute without a value (`disabled: true`); `false`, null and undefined leave
 *   the attribute out, which is what you want for `open`, `hidden` or `disabled`.
 * @param {...(Node | string | number | null | undefined | false | Array<unknown>)} children what goes
 *   inside: texts and elements, arrays of them (from `.map`), and nothing for null, undefined or false
 * @returns {HTMLElement}
 */
export function el(tag, attrs = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on") && typeof value === "function") {
      element.addEventListener(name.slice(2), value);
    } else if (name === "class") {
      element.className = value;
    } else {
      element.setAttribute(name, value === true ? "" : value);
    }
  }
  const content = children.flat().filter((child) => child !== undefined && child !== null && child !== false);
  element.append(...content);      // a string becomes a text node, never HTML
  return element;
}

/** How many sheets have been shown: each one's title gets an id of its own from it. */
let sheetsShown = 0;

/**
 * A sheet over the screen with a title, and whatever else is given to put in it.
 *
 * It is *modal*: a dark veil covers the whole screen behind it, so nothing else can be touched
 * until it is closed. The dialog's name for a screen reader is its title.
 *
 * @param {HTMLElement} host where to put it: the screen's root, so that it goes away with the screen
 * @param {{title: string, className?: string}} options `className` is added to the sheet's class
 * @param {...(Node | string | null | undefined | false | Array<unknown>)} content what goes under the title
 * @returns {{sheet: HTMLElement, close: () => void}} the sheet (to focus something in it), and how
 *   to close it
 */
export function sheetFrame(host, { title, className = "" }, ...content) {
  sheetsShown += 1;
  const titleId = `sheet-title-${sheetsShown}`;
  const sheet = el("section", {
    class: `sheet ${className}`.trim(),
    role: "dialog",
    "aria-modal": "true",
    "aria-labelledby": titleId,
    tabindex: "-1",
  }, el("h2", { id: titleId }, title), content);
  const veil = el("div", { class: "sheet-veil" }, sheet);
  host.append(veil);
  return { sheet, close: () => veil.remove() };
}

/**
 * A sheet over the screen: a title, perhaps a sentence, and a button for each answer.
 *
 * It is *modal*: a dark veil covers the whole screen behind it, so nothing else can be touched
 * until one of its buttons is pressed. Each button closes the sheet, then does what it is for.
 *
 *     showSheet(root, {
 *       title: "Restore unfinished drawing?",
 *       actions: [{label: "Discard", onClick: discard}, {label: "Restore", primary: true, onClick: restore}],
 *     });
 *
 * @param {HTMLElement} host where to put it: the screen's root, so that it goes away with the screen
 * @param {object} options
 * @param {string} options.title
 * @param {string} [options.text]
 * @param {{label: string, primary?: boolean, onClick: () => void}[]} options.actions the buttons, in
 *   order; the primary one is filled in, and has the keyboard's focus to begin with
 * @returns {() => void} closes the sheet without any button being pressed
 */
export function showSheet(host, { title, text, actions }) {
  const buttons = actions.map(({ label, primary, onClick }) =>
    el("button", {
      class: primary ? "btn btn-primary" : "btn",
      type: "button",
      onclick: () => {
        close();
        onClick();
      },
    }, label));
  const { close } = sheetFrame(host, { title },
    text ? el("p", {}, text) : null,
    el("div", { class: "actions" }, buttons));

  const first = actions.findIndex((action) => action.primary);
  buttons[Math.max(first, 0)]?.focus();
  return close;
}

/**
 * A small round patch of a label's colour, beside its name.
 *
 * The colour is set as a style *property*, never written into the `style` text: a property takes
 * a colour or nothing, so a damaged colour from the server cannot carry anything else in with it.
 *
 * @param {string} color "#e6194b"
 * @returns {HTMLElement}
 */
export function swatch(color) {
  const patch = el("span", { class: "swatch", "aria-hidden": "true" });
  patch.style.backgroundColor = color;
  return patch;
}

/**
 * The top of a screen: an optional link back, and the title.
 *
 * @param {object} options
 * @param {string} options.title
 * @param {string} [options.backHref] where the link goes; none if left out
 * @param {string} [options.backLabel] the text of the link (default: "← Back")
 * @returns {HTMLElement}
 */
export function pageHeader({ title, backHref, backLabel }) {
  return el("header", { class: "page-header" },
    backHref ? el("a", { class: "btn btn-quiet", href: backHref }, backLabel ?? `← ${t("common.back")}`) : null,
    el("h1", {}, title));
}

/**
 * How far a project has got: "38 / 250 images · 91 / 600 boxes" and a bar. The boxes are left out
 * for a project that has none.
 *
 * @param {{images_total: number, images_done: number, boxes_total: number, boxes_resolved: number}} progress
 *   as the server gives it (`GET /api/projects` and `GET /api/projects/{p}/queue`)
 * @returns {HTMLElement}
 */
export function progressBlock({ images_total, images_done, boxes_total, boxes_resolved }) {
  const images = t("progress.images", { done: images_done, total: images_total });
  const text = boxes_total > 0
    ? `${images} · ${t("progress.boxes", { done: boxes_resolved, total: boxes_total })}`
    : images;

  const fill = el("div", { class: "bar-fill" });
  fill.style.width = `${images_total > 0 ? Math.round((100 * images_done) / images_total) : 0}%`;
  const bar = el("div", {
    class: "bar",
    role: "progressbar",
    "aria-label": images,
    "aria-valuemin": 0,
    "aria-valuemax": images_total,
    "aria-valuenow": images_done,
  }, fill);

  return el("div", { class: "progress" }, el("p", { class: "progress-text" }, text), bar);
}
