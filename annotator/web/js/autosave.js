/**
 * autosave.js: the unfinished drawing, kept on the iPad so that a reload does not lose it.
 *
 * While an annotation is being drawn, the image screen saves it here a second after each stroke
 * (a *draft*), and throws the draft away when the drawing is cancelled or saved to the server. If
 * the page is reloaded in between (Safari reloads a tab that was in the background too long; a
 * finger hits the reload button), the image screen finds the draft when the image opens again and
 * offers to restore it.
 *
 * The drafts are kept in the browser's **IndexedDB**, a small database that each web address has
 * on the device. (localStorage, used for the settings, takes only text; a draft holds a picture,
 * a Blob.) There is one database, `annotator-drafts`, with one *object store* (a table of key ->
 * value), `drafts`. The key is `"<project>/<image>"` (`draftKey`), so each image has at most one
 * draft, and the value is
 *
 *     {annotationId, clientUuid, offsetX, offsetY, png, savedAt, activeSeconds, strokeCount,
 *      revision, uncertain}
 *
 * `annotationId` is null for a new annotation; `clientUuid` is the id it was given at "Draw"
 * (uuid.js); `png` is the crop of the drawing (drawing.js `exportCrop`), whose top-left corner goes
 * at (offsetX, offsetY) of the display image; `savedAt` is when, as ISO text; `activeSeconds` and
 * `strokeCount` are the effort the drawing took so far (drawing-session.js), so that a restored
 * drawing goes on counting from there; `revision` counts the changes the picture has had, and
 * `uncertain` lists the uploads of a new drawing that may have reached the server without an answer
 * (`[{revision, seconds, strokes}]`), so that a restored drawing is still brought up to date with
 * what the server kept (retry.js). (Older drafts have none of the last four.)
 *
 * **It never fails.** IndexedDB can be missing, or refuse (a private window, storage that is full
 * or blocked). Then nothing is kept: `saveDraft` and `clearDraft` answer false, `getDraft` null,
 * and the console says so once. Drawing goes on as before, only without the safety net.
 *
 * **One operation at a time, in the order asked.** A clear asked for while a save is still being
 * written waits for it, so a drawing that was cancelled never comes back from a late save.
 *
 * **No connection is kept.** Each operation opens the database, does its one thing and closes
 * it: there is nothing to close when the screen is left, and no connection that the system may
 * have cut while the iPad slept.
 *
 * Like the other plain modules of the page, this one touches the browser (`indexedDB`) only inside
 * its functions, never when it is loaded, so that Node can load it for the tests.
 */

/** The database's name, its version (1 since the store was made), and its one store. */
const DATABASE = "annotator-drafts";
const VERSION = 1;
const STORE = "drafts";

/** The end of the line of operations: each new one starts when the one before it is done. */
let line = Promise.resolve();

/** Whether the console has been told that drafts cannot be kept here. */
let warned = false;

/**
 * The key of an image's draft.
 *
 * @param {string} project
 * @param {string} imageId
 * @returns {string} "project/imageId" (a project's name has no "/" in it, nor has a file name)
 */
export function draftKey(project, imageId) {
  return `${project}/${imageId}`;
}

/**
 * Keep the draft of an image, in place of the one before.
 *
 * @param {string} key from `draftKey`
 * @param {{annotationId: number | null, clientUuid: string | null, offsetX: number, offsetY: number,
 *   png: Blob, savedAt: string, activeSeconds: number, strokeCount: number, revision: number,
 *   uncertain: {revision: number, seconds: number, strokes: number}[]}} draft
 * @returns {Promise<boolean>} whether it was kept
 */
export function saveDraft(key, draft) {
  return inLine("save", false, async () => {
    await withStore("readwrite", (store) => store.put(draft, key));
    return true;
  });
}

/**
 * The draft of an image, if there is one.
 *
 * @param {string} key from `draftKey`
 * @returns {Promise<object | null>} the draft as it was saved, or null
 */
export function getDraft(key) {
  return inLine("read", null, async () => (await withStore("readonly", (store) => store.get(key))) ?? null);
}

/**
 * Throw the draft of an image away (there may be none).
 *
 * @param {string} key from `draftKey`
 * @returns {Promise<boolean>} whether the store was reached
 */
export function clearDraft(key) {
  return inLine("clear", false, async () => {
    await withStore("readwrite", (store) => store.delete(key));
    return true;
  });
}

/**
 * Run `operation` after the ones asked for before it. If it fails, the answer is `fallback`, and
 * the first failure is told to the console.
 */
function inLine(what, fallback, operation) {
  const result = line.then(operation).catch((error) => {
    if (!warned) {
      warned = true;
      console.warn(`Autosave: could not ${what} a draft, so unfinished drawings are not kept on this device.`, error);
    }
    return fallback;
  });
  line = result;      // (it never rejects: a failure has become the fallback)
  return result;
}

/** Open the database, making its store the first time. */
function openDatabase() {
  return new Promise((resolve, reject) => {
    const request = globalThis.indexedDB.open(DATABASE, VERSION);      // throws if there is no IndexedDB
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

/**
 * Do one request on the store, in a transaction of its own, and close the database. Waits until
 * the transaction is *complete*, which is when what was written is really kept.
 *
 * @param {"readonly" | "readwrite"} mode
 * @param {(store: IDBObjectStore) => IDBRequest} ask makes the request
 * @returns {Promise<any>} the request's result
 */
async function withStore(mode, ask) {
  const database = await openDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(STORE, mode);
      const request = ask(transaction.objectStore(STORE));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = () => reject(transaction.error ?? request.error);
      transaction.onabort = () => reject(transaction.error ?? new Error("the transaction was aborted"));
    });
  } finally {
    database.close();
  }
}
