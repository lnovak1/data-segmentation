/**
 * Stand-ins for the browser, shared by the tests of the web client.
 *
 * The client's modules use things that only a browser has: `localStorage`, `window` events and
 * `location`. Node has `fetch` and nothing else of these, so a test that needs one puts a fake in
 * place with a helper below and takes it away afterwards. Every helper gives back a `restore`
 * function (or an object that has one): pass it to `t.after(...)` so that it runs even if the test
 * fails, and one test cannot leave something behind for the next.
 *
 * This file is not a test (its name does not end in `.test.mjs`), so the test runner skips it.
 */

/**
 * Put `value` at `globalThis[name]` (a property that may not exist in Node).
 *
 * @param {string} name
 * @param {unknown} value
 * @returns {() => void} a function that puts back what was there before
 */
export function setGlobal(name, value) {
  const original = Object.getOwnPropertyDescriptor(globalThis, name);
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  return () => {
    if (original) Object.defineProperty(globalThis, name, original);
    else delete globalThis[name];
  };
}

/**
 * A `localStorage` that lives in a Map. `data` is the Map, for a test to look into.
 *
 * @param {Record<string, string>} [initial] what is stored before the test begins
 */
export function fakeStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key) => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => void data.set(key, String(value)),
  };
}

/**
 * Replace `fetch`. `handler(url, init)` makes the answer (see `jsonResponse`) or throws, as a
 * network that is down does.
 *
 * @param {(url: string, init: RequestInit) => Response | Promise<Response>} handler
 * @returns {{calls: {url: string, init: RequestInit}[], restore: () => void}} `calls` lists the
 *   requests that were made
 */
export function fakeFetch(handler) {
  const calls = [];
  const restore = setGlobal("fetch", async (url, init = {}) => {
    calls.push({ url, init });
    return handler(url, init);
  });
  return { calls, restore };
}

/** A JSON answer, as the server gives them. */
export function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/**
 * Stand in for `window.dispatchEvent`, and write down the type of every event that is sent.
 *
 * @returns {{types: string[], restore: () => void}}
 */
export function captureEvents() {
  const types = [];
  const restore = setGlobal("dispatchEvent", (event) => {
    types.push(event.type);
    return true;
  });
  return { types, restore };
}
