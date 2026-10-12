/**
 * storage.js: localStorage that never throws.
 *
 * The page remembers a few small things between visits: the language, the annotator's name and
 * the brightness, contrast and gamma the expert likes. They are kept in the browser's
 * `localStorage`, a store of texts (key -> text) that belongs to this web address.
 *
 * `localStorage` is not always there. Node has none (the tests run in Node), and Safari throws an
 * error when a page that may not store anything asks for it, or when the storage is full. Reading
 * and writing through `load` and `save` turns all of that into "nothing is remembered": the page
 * works just the same, and the next visit starts from the defaults.
 *
 * Like the other plain modules of the page, this one touches the browser only inside its
 * functions, never when it is loaded, so that Node can load it for the tests.
 */

import { normalizeAdjustments } from "./lut.js";

/** The key under which the annotator's name is remembered; the login screen fills its field from it. */
export const NAME_KEY = "annotator-name";

/** The page's localStorage, or null if there is none or the browser refuses to hand it over. */
function backend() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;      // Safari throws a SecurityError when the property itself is read
  }
}

/**
 * Read a remembered text.
 *
 * @param {string} key
 * @returns {string | null} the text, or null if there is none (or no storage)
 */
export function load(key) {
  try {
    return backend()?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

/**
 * Remember a value (as text) until it is saved again.
 *
 * @param {string} key
 * @param {unknown} value
 * @returns {boolean} true if it was stored, false if there is no storage or it refused
 */
export function save(key, value) {
  const storage = backend();
  if (storage === null) return false;
  try {
    storage.setItem(key, String(value));
    return true;
  } catch {
    return false;      // storage full, or private mode
  }
}

/** The name the annotator typed last time, or an empty text. */
export function rememberedName() {
  return load(NAME_KEY) ?? "";
}

/**
 * The key under which one annotator's image adjustments are remembered for one project:
 * "adj/Pai/CariesXrays". The settings that make a lesion stand out depend on the project's images
 * and on whose eyes are looking, so they are kept apart for each pair.
 *
 * @param {string} annotator
 * @param {string} project
 * @returns {string}
 */
export function adjustmentsKey(annotator, project) {
  return `adj/${annotator}/${project}`;
}

/**
 * The adjustments (brightness, contrast, gamma, invert) this annotator left on in this project,
 * or the ones that change nothing if there are none or what is stored cannot be used.
 *
 * @param {string} annotator
 * @param {string} project
 * @returns {{brightness: number, contrast: number, gamma: number, invert: boolean}}
 */
export function loadAdjustments(annotator, project) {
  let stored = null;
  try {
    stored = JSON.parse(load(adjustmentsKey(annotator, project)));      // JSON.parse(null) is null
  } catch {
    // damaged text: start again from the defaults
  }
  return normalizeAdjustments(stored);
}

/**
 * Remember the adjustments of this annotator in this project.
 *
 * @param {string} annotator
 * @param {string} project
 * @param {{brightness: number, contrast: number, gamma: number, invert: boolean}} adjustments
 * @returns {boolean} true if they were stored, false if there is no storage or it refused
 */
export function saveAdjustments(annotator, project, adjustments) {
  return save(adjustmentsKey(annotator, project), JSON.stringify(normalizeAdjustments(adjustments)));
}
