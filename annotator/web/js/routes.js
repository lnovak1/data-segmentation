/**
 * routes.js: the addresses of the screens.
 *
 * The page is a single HTML file. Which screen is showing is written in the *hash* of the web
 * address, the part after "#" (http://ipad-address:8765/#/p/dev). The hash can change without the
 * page being loaded again, the Back button of the browser follows it, and the server needs to
 * know nothing about it, which is why it is used here.
 *
 *     #/                          the project picker
 *     #/login                     the login (#/login?next=... says where to go afterwards)
 *     #/p/<project>               one project: its progress and the next image (?all-done=1:
 *                                 the queue was just finished, say so)
 *     #/p/<project>/review        the images that are done
 *     #/p/<project>/labels        the project's labels: rename, delete
 *     #/p/<project>/i/<image>     one image
 *
 * `hashFor` builds these addresses (encoding the names in them) and `parseHash` reads them back,
 * so no other file writes or splits an address by hand. They are pure functions and can be tested
 * in Node. Only `navigate` touches the browser, and only when it is called.
 */

const encode = encodeURIComponent;

/** Builds the address of each screen. Names are encoded, so any file name is safe in an address. */
export const hashFor = {
  /** @param {string} [next] the address to go to after logging in */
  login: (next) => (next ? `#/login?next=${encode(next)}` : "#/login"),
  projects: () => "#/",
  /** @param {{allDone?: boolean}} [options] allDone: the expert has just finished the whole queue */
  project: (project, { allDone = false } = {}) => `#/p/${encode(project)}${allDone ? "?all-done=1" : ""}`,
  review: (project) => `#/p/${encode(project)}/review`,
  labels: (project) => `#/p/${encode(project)}/labels`,
  image: (project, image) => `#/p/${encode(project)}/i/${encode(image)}`,
};

/**
 * Read an address.
 *
 * @param {string} [hash] what `location.hash` says, with or without the "#"
 * @returns {{name: string, params: Record<string, string>, query: Record<string, string>} | null}
 *   `name` is "projects", "login", "project", "review", "labels" or "image"; `params` holds the names
 *   written in the address ({project, image}), decoded; `query` the part after "?". null if the
 *   address is none of ours.
 */
export function parseHash(hash = "") {
  const text = String(hash).replace(/^#/, "");
  const cut = text.indexOf("?");
  const path = cut === -1 ? text : text.slice(0, cut);
  const query = Object.fromEntries(new URLSearchParams(cut === -1 ? "" : text.slice(cut + 1)));

  // Only the slashes at the two ends are dropped: "p//review" has an empty name in the middle,
  // and that is not an address of ours.
  const trimmed = path.replace(/^\/+|\/+$/g, "");
  let parts;
  try {
    parts = trimmed === "" ? [] : trimmed.split("/").map(decodeURIComponent);
  } catch {
    return null;      // a "%" that is not followed by two hex digits
  }

  const route = (name, params = {}) => ({ name, params, query });
  const [first, project, third, image] = parts;
  if (parts.length === 0) return route("projects");
  if (parts.length === 1 && first === "login") return route("login");
  if (first === "p" && project) {
    if (parts.length === 2) return route("project", { project });
    if (parts.length === 3 && third === "review") return route("review", { project });
    if (parts.length === 3 && third === "labels") return route("labels", { project });
    if (parts.length === 4 && third === "i" && image) return route("image", { project, image });
  }
  return null;
}

/**
 * The address to go to after logging in, if the one in `?next=` is safe to use.
 *
 * An address of ours, other than the login itself. Anything else (empty, another site, a
 * "javascript:" address) is refused, because `next` comes from the address bar and anyone can
 * write anything there.
 *
 * @param {unknown} next
 * @returns {string | null}
 */
export function returnTarget(next) {
  if (typeof next !== "string" || !next.startsWith("#/")) return null;
  const route = parseHash(next);
  return route !== null && route.name !== "login" ? next : null;
}

/**
 * Go to a screen.
 *
 * Changing the hash makes the browser send "hashchange", which `main.js` answers by drawing the
 * screen. If the hash is the one the page is at already, the browser sends nothing, so the event
 * is sent from here: going to the screen you are on draws it again.
 *
 * @param {string} hash for example `hashFor.project("dev")`
 * @param {object} [options]
 * @param {boolean} [options.replace] replace the current entry of the history instead of adding
 *   one, so that Back does not return to it (used when leaving the login, and when sent to it)
 */
export function navigate(hash, { replace = false } = {}) {
  const here = globalThis.location;
  if (home(here.hash) === home(hash)) {
    globalThis.dispatchEvent(new Event("hashchange"));
  } else if (replace) {
    here.replace(hash);
  } else {
    here.hash = hash;
  }
}

/** "", "#" and "#/" are three ways of writing the same address. */
function home(hash) {
  return hash === "" || hash === "#" ? "#/" : hash;
}
