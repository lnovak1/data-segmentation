/**
 * api.js: how the page talks to the server. Everything goes through `api()`.
 *
 * The server answers in JSON (see annotator/annotator/interfaces/web/errors.py for the errors).
 * `api()` hides the repetitive parts of `fetch`: it sends the JSON the way the server wants it,
 * turns an answer that is not a success into an exception, and tells the rest of the page when
 * the session is over. The screens only say what they want:
 *
 *     const projects = await api(apiPath("projects"));
 *     await api(apiPath("projects", "dev", "images", "img_a", "done"), {method: "POST"});
 *
 * **The session** is a cookie that the server sets at login (HttpOnly: no script can read it).
 * The browser sends it by itself with every request to the same address, so nothing here handles
 * it. When it is missing or has expired, the server answers 401, and `api()` sends the event
 * "auth-required" on `window`; `main.js` listens for it and shows the login screen. The one
 * exception is the login itself (the expert's, and the admin's too: the admin page, js/admin/,
 * uses this module as well), where a 401 just means that the passcode was wrong.
 *
 * **Every write of the admin page says that it is JSON.** The admin's server refuses (415) a request
 * that changes something and does not carry `Content-Type: application/json`, even one with nothing
 * to say, so the admin page passes `json: {}` for a refresh or a delete:
 * `api(path, {method: "DELETE", json: {}})`. (The iPad's page does not: its routes have no such rule.)
 *
 * Like the other plain modules of the page, this one touches the browser (`window`) only inside
 * its functions, never when it is loaded, so that Node can load it for the tests.
 */

/** The address of the expert's login. It needs no session (nor does the admin's, below). */
export const LOGIN_PATH = "/api/login";

/** The address of the admin's login (the admin page, js/admin/). A 401 from it is a wrong passcode too. */
export const ADMIN_LOGIN_PATH = "/api/admin/login";

/**
 * An answer from the server that is not a success, or no answer at all.
 *
 * `status` is the HTTP status (404, 409, ...), or 0 when no answer came: the network is down or
 * the server is off. `body` is the JSON the server sent, which always has `error` (a short code
 * such as "version_conflict") and `message`, and may have more (`current_version`, `box_ids`...).
 * For status 0 the body is `{error: "network", message}`.
 */
export class ApiError extends Error {
  /**
   * @param {number} status
   * @param {{error: string, message: string, [key: string]: unknown}} body
   */
  constructor(status, body) {
    super(body?.message ?? `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

/**
 * Whether this error means "there is no session": a 401 that did not come from a login.
 * (The answer to a wrong passcode is a 401 as well, but that one is not an `ApiError` of this
 * kind: it is shown on the login form, not by the router.)
 *
 * @param {unknown} error
 * @returns {boolean}
 */
export function isUnauthorized(error) {
  return error instanceof ApiError && error.status === 401;
}

/**
 * Build the address of an API route from its parts, encoding each part.
 *
 * An image's id is its file name without the extension, so it may hold spaces, "#" or "?",
 * which would change the address if they were written into it as they are.
 *
 *     apiPath("projects", "dev", "images", "a b")   // "/api/projects/dev/images/a%20b"
 *
 * @param {...string} parts
 * @returns {string}
 */
export function apiPath(...parts) {
  return `/api/${parts.map((part) => encodeURIComponent(part)).join("/")}`;
}

/**
 * Ask the server for something.
 *
 * @param {string} path the address, for example from `apiPath(...)`
 * @param {object} [options]
 * @param {string} [options.method] "GET" (the default), "POST", "PUT", "PATCH" or "DELETE"
 * @param {unknown} [options.json] a value to send as the JSON body
 * @param {FormData} [options.form] a form to send as the body (an upload: a mask and its meta)
 * @param {AbortSignal} [options.signal] to give up waiting, for example when the screen is left
 * @returns {Promise<any>} the parsed JSON of the answer; for an answer that is not JSON (a
 *   picture) a Blob
 * @throws {ApiError} if the answer is not a success (status 0 if there was none)
 * @throws {DOMException} named "AbortError" if `signal` fired; that one is not an ApiError,
 *   because nobody is waiting for the answer any more
 */
export async function api(path, { method = "GET", json, form, signal } = {}) {
  const init = { method, signal, credentials: "same-origin" };
  if (json !== undefined) {
    // The server answers 422 to a JSON body that does not say it is JSON, so the header is not optional.
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(json);
  } else if (form !== undefined) {
    // No Content-Type here: the browser writes "multipart/form-data; boundary=..." itself, and
    // the boundary must be the one it used to cut the form up.
    init.body = form;
  }

  const response = await reachingTheServer(fetch(path, init));

  if (response.ok) {
    return reachingTheServer(isJson(response) ? response.json() : response.blob());
  }

  const body = (isJson(response) ? await response.json().catch(() => null) : null) ?? {
    error: "http_error",
    message: response.statusText || `HTTP ${response.status}`,
  };
  if (response.status === 401 && path !== LOGIN_PATH && path !== ADMIN_LOGIN_PATH) {
    globalThis.dispatchEvent?.(new Event("auth-required"));
  }
  throw new ApiError(response.status, body);
}

/** Whether the answer says that it holds JSON. */
function isJson(response) {
  return (response.headers.get("Content-Type") ?? "").includes("json");
}

/**
 * Wait for something that comes over the network. If that fails (the iPad has lost the Wi-Fi, the
 * server is off, the connection broke halfway) the failure becomes an ApiError with status 0, so
 * a screen has one kind of error to deal with. An abort is passed on as it is.
 *
 * @template T
 * @param {Promise<T>} promise
 * @returns {Promise<T>}
 */
async function reachingTheServer(promise) {
  try {
    return await promise;
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new ApiError(0, { error: "network", message: String(error?.message ?? error) });
  }
}
