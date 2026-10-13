/**
 * errors.js: what the person reads when something goes wrong.
 *
 * The server's errors are JSON with a short code in `error` (annotator/annotator/interfaces/web/errors.py
 * lists them) and an English `message` meant for whoever looks after the program. The person on the iPad gets
 * a sentence in his own language instead. The sentence for a code is the text `error.<code>` in
 * i18n.js, so to teach the page a new error, add that text in both languages.
 *
 * It looks at an error only through `status` and `body`, as an `ApiError` has them, so it does
 * not need api.js and works for any exception.
 */

import { hasKey, t } from "./i18n.js";

/**
 * The text to show for an error.
 *
 *  - a code the page has a text for: that text (which may use the server's `{message}`). This
 *    includes "network", the code `api()` gives when no answer came at all (status 0);
 *  - anything else: a general sentence that carries the server's message, or the status.
 *
 * @param {unknown} error usually an ApiError, but a bug in the page can end up here too
 * @returns {string} in the current language
 */
export function errorText(error) {
  const status = error?.status;
  const code = error?.body?.error;
  const message = error?.body?.message ?? error?.message ?? "";

  if (typeof code === "string" && hasKey(`error.${code}`)) {
    return t(`error.${code}`, { message });
  }
  return t("problem.generic", { detail: message || (status ? `HTTP ${status}` : String(error)) });
}
