/**
 * Tests for web/js/autosave.js: the unfinished drawing kept on the iPad (IndexedDB), so that a
 * reload does not lose it.
 *
 * Node has no IndexedDB, so the tests put a small fake in its place (`fakeIndexedDB` below): one
 * that answers asynchronously, as a browser's does, and keeps its data in Maps that a test can
 * look into. What they guard: the names of the database, the store and the key (a draft saved by
 * one visit must be found by the next); a save and a clear asked for one after the other happen in
 * that order, so a drawing that was cancelled never comes back; no connection is held between
 * operations; and where IndexedDB is missing or refuses (a private window), the drafts quietly do
 * nothing, with one warning in the console. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { setGlobal } from "./helpers.mjs";

/** A fresh copy of the module (its memory of having warned starts empty): the name makes it a new one. */
let copies = 0;
const freshModule = () => import(`../../web/js/autosave.js?copy=${++copies}`);

/** Run `fn` a moment later, as a browser answers an IndexedDB request. */
const later = (fn) => setTimeout(fn, 0);

/**
 * An IndexedDB with what autosave.js uses: `open` (with "upgradeneeded" for a new database),
 * `transaction`, `objectStore`, `put`, `get` and `delete`, each request answered a moment later and
 * each transaction completed after its request. `databases` holds the data: name -> {version,
 * stores: Map(store -> Map(key -> value))}; `opened` and `closed` count the connections.
 *
 * @param {{failOpen?: boolean}} [options] failOpen: every `open` fails, as in a window that may not store anything
 */
function fakeIndexedDB({ failOpen = false } = {}) {
  const databases = new Map();
  const factory = { databases, opened: 0, closed: 0, open };

  function open(name, version) {
    const request = { result: undefined, error: null, onsuccess: null, onerror: null, onupgradeneeded: null };
    later(() => {
      if (failOpen) {
        request.error = new Error("the user denied permission to access the database");
        request.onerror?.({ target: request });
        return;
      }
      if (!databases.has(name)) databases.set(name, { version: 0, stores: new Map() });
      const database = databases.get(name);
      request.result = connect(database);
      if (version > database.version) {
        database.version = version;
        request.onupgradeneeded?.({ target: request });
      }
      request.onsuccess?.({ target: request });
    });
    return request;
  }

  function connect(database) {
    factory.opened += 1;
    return {
      createObjectStore(store) {
        database.stores.set(store, new Map());
      },
      transaction(storeName, mode) {
        const data = database.stores.get(storeName);
        if (data === undefined) throw new Error(`NotFoundError: no store "${storeName}"`);
        const transaction = { oncomplete: null, onerror: null, onabort: null, error: null };
        const ask = (run) => {
          const request = { result: undefined, onsuccess: null, onerror: null };
          later(() => {
            request.result = run();
            request.onsuccess?.({ target: request });
            later(() => transaction.oncomplete?.());
          });
          return request;
        };
        const writable = () => {
          if (mode !== "readwrite") throw new Error("ReadOnlyError");
        };
        transaction.objectStore = () => ({
          put: (value, key) => ask(() => (writable(), data.set(key, value), key)),
          get: (key) => ask(() => data.get(key)),
          delete: (key) => ask(() => (writable(), data.delete(key), undefined)),
        });
        return transaction;
      },
      close() {
        factory.closed += 1;
      },
    };
  }

  return factory;
}

/** A draft as the image screen makes it. */
function aDraft(savedAt = "2026-10-12T10:00:00.000Z") {
  return {
    annotationId: null,
    clientUuid: "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d",
    offsetX: 12,
    offsetY: 30,
    png: new Blob(["png bytes"], { type: "image/png" }),
    savedAt,
  };
}

// --------------------------------------------------------------------------- with IndexedDB

test("the draft key is the project and the image, joined by a slash", async () => {
  const { draftKey } = await freshModule();
  assert.equal(draftKey("dev", "img_a"), "dev/img_a");
});

test("a saved draft is read back under its key, from the store drafts of the database annotator-drafts", async (t) => {
  const idb = fakeIndexedDB();
  t.after(setGlobal("indexedDB", idb));
  const { getDraft, saveDraft } = await freshModule();
  const draft = aDraft();

  assert.equal(await saveDraft("dev/img_a", draft), true);
  assert.deepEqual(await getDraft("dev/img_a"), draft);
  assert.deepEqual([...idb.databases.keys()], ["annotator-drafts"]);
  assert.deepEqual([...idb.databases.get("annotator-drafts").stores.keys()], ["drafts"]);
  assert.equal(idb.databases.get("annotator-drafts").stores.get("drafts").get("dev/img_a"), draft);
});

test("each image has its own draft, and one with none gives null", async (t) => {
  t.after(setGlobal("indexedDB", fakeIndexedDB()));
  const { getDraft, saveDraft } = await freshModule();
  const first = aDraft("2026-10-12T10:00:00.000Z");
  const second = aDraft("2026-10-12T11:00:00.000Z");
  await saveDraft("dev/img_a", first);
  await saveDraft("dev/img_b", second);

  assert.equal((await getDraft("dev/img_a")).savedAt, first.savedAt);
  assert.equal((await getDraft("dev/img_b")).savedAt, second.savedAt);
  assert.equal(await getDraft("dev/img_c"), null);
  assert.equal(await getDraft("other/img_a"), null, "the same image name in another project");
});

test("a later save replaces the draft", async (t) => {
  t.after(setGlobal("indexedDB", fakeIndexedDB()));
  const { getDraft, saveDraft } = await freshModule();
  await saveDraft("dev/img_a", aDraft("2026-10-12T10:00:00.000Z"));
  await saveDraft("dev/img_a", aDraft("2026-10-12T10:00:05.000Z"));
  assert.equal((await getDraft("dev/img_a")).savedAt, "2026-10-12T10:00:05.000Z");
});

test("clearDraft removes the draft", async (t) => {
  t.after(setGlobal("indexedDB", fakeIndexedDB()));
  const { clearDraft, getDraft, saveDraft } = await freshModule();
  await saveDraft("dev/img_a", aDraft());
  assert.equal(await clearDraft("dev/img_a"), true);
  assert.equal(await getDraft("dev/img_a"), null);
});

test("a clear asked for right after a save, without waiting for it, still comes after it", async (t) => {
  // (Cancel while the last draft is still being written: the drawing must not come back.)
  t.after(setGlobal("indexedDB", fakeIndexedDB()));
  const { clearDraft, getDraft, saveDraft } = await freshModule();
  await Promise.all([saveDraft("dev/img_a", aDraft()), clearDraft("dev/img_a")]);
  assert.equal(await getDraft("dev/img_a"), null);

  await Promise.all([clearDraft("dev/img_a"), saveDraft("dev/img_a", aDraft())]);
  assert.notEqual(await getDraft("dev/img_a"), null, "and a save after a clear is kept");
});

test("no connection to the database is held between operations", async (t) => {
  const idb = fakeIndexedDB();
  t.after(setGlobal("indexedDB", idb));
  const { clearDraft, getDraft, saveDraft } = await freshModule();
  await saveDraft("dev/img_a", aDraft());
  await getDraft("dev/img_a");
  await clearDraft("dev/img_a");
  assert.equal(idb.opened, 3);
  assert.equal(idb.closed, 3);
});

// --------------------------------------------------------------------------- without it

test("without IndexedDB nothing is kept and nothing fails: a single warning, and the screen goes on", async (t) => {
  t.after(setGlobal("indexedDB", undefined));
  const warn = t.mock.method(console, "warn", () => {});
  const { clearDraft, getDraft, saveDraft } = await freshModule();

  assert.equal(await saveDraft("dev/img_a", aDraft()), false);
  assert.equal(await getDraft("dev/img_a"), null);
  assert.equal(await clearDraft("dev/img_a"), false);
  assert.equal(await saveDraft("dev/img_a", aDraft()), false);
  assert.equal(warn.mock.callCount(), 1, "said once, not at every stroke");
});

test("an IndexedDB that refuses to open (a private window) is the same as none", async (t) => {
  t.after(setGlobal("indexedDB", fakeIndexedDB({ failOpen: true })));
  const warn = t.mock.method(console, "warn", () => {});
  const { getDraft, saveDraft } = await freshModule();

  assert.equal(await saveDraft("dev/img_a", aDraft()), false);
  assert.equal(await getDraft("dev/img_a"), null);
  assert.equal(warn.mock.callCount(), 1);
});

test("a page where even looking at indexedDB throws (Safari, storage blocked) does not fail", async (t) => {
  const restore = (() => {
    const original = Object.getOwnPropertyDescriptor(globalThis, "indexedDB");
    Object.defineProperty(globalThis, "indexedDB", {
      configurable: true,
      get() {
        throw new Error("SecurityError: the operation is insecure");
      },
    });
    return () => {
      if (original) Object.defineProperty(globalThis, "indexedDB", original);
      else delete globalThis.indexedDB;
    };
  })();
  t.after(restore);
  t.mock.method(console, "warn", () => {});
  const { getDraft, saveDraft } = await freshModule();

  assert.equal(await saveDraft("dev/img_a", aDraft()), false);
  assert.equal(await getDraft("dev/img_a"), null);
});
