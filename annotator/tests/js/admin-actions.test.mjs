/**
 * Tests for web/js/admin/actions.js: what the admin can do to a project, which two screens offer (the list, on each
 * card, and the project's own screen) and which is therefore written once.
 *
 * The three requests (Refresh, Archive/Unarchive, Delete) are tested against a `fetch` that is a fake (helpers.mjs):
 * what is sent, with the JSON body that the admin's server insists on, and what comes back. `runAction`, which wraps
 * a button's work (busy, a failure told, a stale screen read again), is given a button and a notice that are plain
 * objects, since all it does to them is set a few properties and call two methods. The elements that these pieces
 * draw are checked in a browser. Run the tests with `node --test annotator/tests/js/`.
 *
 * **The language is not relied on across a wait.** All the test files run in one process (index.js), and a few of
 * them set the language in a hook that runs at a time of its own. A test that sets the language and then waits for
 * something (a request, even a fake one) may find another language when it comes back. So the tests here that wait
 * check a sentence against the sentence of *either* language (`eitherLanguage`), and only the tests that never wait
 * set the language and look at the text at once.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { ApiError } from "../../web/js/api.js";
import { STRINGS, setLang } from "../../web/js/i18n.js";
import {
  archiveNotice,
  archiveProject,
  deleteProject,
  refreshProject,
  runAction,
} from "../../web/js/admin/actions.js";
import { fakeFetch, jsonResponse } from "./helpers.mjs";

/** The text of a key in each language, for a check that must hold whichever language is in use (see above). */
const eitherLanguage = (key) => [STRINGS.pt[key], STRINGS.en[key]];

// --------------------------------------------------------------------------- refreshProject

test("refreshProject asks for the refresh with an empty JSON body, which the admin's server insists on", async (context) => {
  const answer = { added: 1, missing: 0, requeued: 2, problems: ["dev/images/x.png: is not a picture"] };
  const net = fakeFetch(() => jsonResponse(answer));
  context.after(net.restore);

  const outcome = await refreshProject("dev");

  assert.deepEqual(outcome, { done: answer });
  const { url, init } = net.calls[0];
  assert.equal(url, "/api/admin/projects/dev/refresh");
  assert.equal(init.method, "POST");
  assert.equal(init.headers["Content-Type"], "application/json");
  assert.equal(init.body, "{}");
});

test("refreshProject writes the project's name into the address, encoded", async (context) => {
  const net = fakeFetch(() => jsonResponse({ added: 0, missing: 0, requeued: 0, problems: [] }));
  context.after(net.restore);

  await refreshProject("Caries X/#?");

  assert.equal(net.calls[0].url, "/api/admin/projects/Caries%20X%2F%23%3F/refresh");
});

test("refreshProject gives the abort signal to fetch", async (context) => {
  const net = fakeFetch(() => jsonResponse({ added: 0, missing: 0, requeued: 0, problems: [] }));
  context.after(net.restore);
  const controller = new AbortController();

  await refreshProject("dev", { signal: controller.signal });

  assert.equal(net.calls[0].init.signal, controller.signal);
});

test("refreshProject makes an outcome of a queue file that cannot be read (409 with the report)", async (context) => {
  // The server answers 409 project_problems with the report of what is wrong. That is what a refresh *says*, so it
  // comes back as an outcome to show, the server's sentences as they are; it is not a failure to tell in a line.
  const report = { name: "dev", problems: ["dev/splits.json must be a JSON object like {...}"], warnings: [] };
  const net = fakeFetch(() => jsonResponse(
    { error: "project_problems", message: "the project has 1 problem: dev/splits.json must ...", report }, 409));
  context.after(net.restore);

  const outcome = await refreshProject("dev");

  assert.deepEqual(Object.keys(outcome).sort(), ["failed", "lines"]);
  assert.deepEqual(outcome.lines, report.problems);                       // the server's lines, untouched
  assert.ok(eitherLanguage("admin.error.project_problems").includes(outcome.failed), outcome.failed);
});

test("refreshProject lets every other failure through, for the screen to tell in a line", async (context) => {
  for (const [status, body] of [
    [422, { error: "invalid_path", message: "'dev/images' is not a folder in the data folder" }],
    [404, { error: "unknown_project", message: "there is no project named 'dev'" }],
    [409, { error: "in_use", message: "something else" }],        // a conflict without a report is no outcome
  ]) {
    const net = fakeFetch(() => jsonResponse(body, status));
    try {
      await assert.rejects(refreshProject("dev"), (error) => {
        assert.ok(error instanceof ApiError);
        assert.equal(error.status, status);
        assert.equal(error.body.error, body.error);
        return true;
      }, `${status} ${body.error}`);
    } finally {
      net.restore();
    }
  }
});

test("refreshProject lets a network that is down through, as an ApiError with status 0", async (context) => {
  const net = fakeFetch(() => {
    throw new TypeError("Failed to fetch");
  });
  context.after(net.restore);

  await assert.rejects(refreshProject("dev"), (error) => error instanceof ApiError && error.status === 0);
});

// --------------------------------------------------------------------------- archiveProject, archiveNotice

test("archiveProject sends {archived: true} to archive and {archived: false} to bring the project back", async (context) => {
  const net = fakeFetch((url, init) => jsonResponse({ name: "dev", archived: JSON.parse(init.body).archived }));
  context.after(net.restore);

  const archived = await archiveProject("dev", true);
  const brought = await archiveProject("dev", false);

  assert.deepEqual([archived.archived, brought.archived], [true, false]);       // the summary that comes back
  for (const call of net.calls) {
    assert.equal(call.url, "/api/admin/projects/dev");
    assert.equal(call.init.method, "PATCH");
    assert.equal(call.init.headers["Content-Type"], "application/json");
  }
  assert.deepEqual(net.calls.map((call) => JSON.parse(call.init.body)), [{ archived: true }, { archived: false }]);
});

test("archiveProject lets a failure through", async (context) => {
  const net = fakeFetch(() => jsonResponse({ error: "unknown_project", message: "there is no project named 'dev'" }, 404));
  context.after(net.restore);

  await assert.rejects(archiveProject("dev", true), (error) => error instanceof ApiError && error.status === 404);
});

test("archiveNotice says which project was archived or brought back, in both languages", (context) => {
  context.after(() => setLang("pt"));

  setLang("pt");
  assert.equal(archiveNotice({ name: "dev", archived: true }), "Projeto “dev” arquivado.");
  assert.equal(archiveNotice({ name: "dev", archived: false }), "Projeto “dev” desarquivado.");
  setLang("en");
  assert.equal(archiveNotice({ name: "dev", archived: true }), "Project “dev” archived.");
  assert.equal(archiveNotice({ name: "dev", archived: false }), "Project “dev” unarchived.");
});

// --------------------------------------------------------------------------- deleteProject

test("deleteProject sends a DELETE with an empty JSON body, and gives back the project as it was", async (context) => {
  const summary = { name: "dev", archived: false, can_delete: true };
  const net = fakeFetch(() => jsonResponse(summary));
  context.after(net.restore);

  const deleted = await deleteProject("dev");

  assert.deepEqual(deleted, summary);
  const { url, init } = net.calls[0];
  assert.equal(url, "/api/admin/projects/dev");
  assert.equal(init.method, "DELETE");
  assert.equal(init.headers["Content-Type"], "application/json");
  assert.equal(init.body, "{}");
});

test("deleteProject lets the refusal of a project that has work through (409 in_use)", async (context) => {
  const net = fakeFetch(() => jsonResponse(
    { error: "in_use", message: "the project has annotations or box decisions, so it cannot be deleted" }, 409));
  context.after(net.restore);

  await assert.rejects(deleteProject("dev"), (error) => error.status === 409 && error.body.error === "in_use");
});

// --------------------------------------------------------------------------- runAction

/** A button as `runAction` sees it: a text, and whether it can be pressed. */
function fakeButton(text = "Refresh") {
  return { textContent: text, disabled: false };
}

/** A notice that writes down what it is told, and a list of everything that happened, in order, in `events`. */
function fakeNotice(events = []) {
  return {
    events,
    say: (text, isProblem = false) => events.push(["say", text, isProblem]),
    clear: () => events.push(["clear"]),
  };
}

test("runAction clears the notice, puts the button out of use with its busy text, and gives it back as it was", async () => {
  const button = fakeButton("Refresh");
  const notice = fakeNotice();
  let during;

  await runAction(button, async () => {
    during = { disabled: button.disabled, text: button.textContent };
  }, { notice, busyText: "Refreshing…" });

  assert.deepEqual(during, { disabled: true, text: "Refreshing…" });
  assert.deepEqual({ disabled: button.disabled, text: button.textContent }, { disabled: false, text: "Refresh" });
  assert.deepEqual(notice.events, [["clear"]]);          // the work says what it did; a success says nothing by itself
});

test("runAction does not change the button's text without a busy text", async () => {
  const button = fakeButton("Archive");

  await runAction(button, async () => {
    assert.equal(button.textContent, "Archive");
  }, { notice: fakeNotice() });

  assert.equal(button.textContent, "Archive");
});

test("runAction works without a notice or options at all", async () => {
  const button = fakeButton();
  await runAction(button, async () => {});
  await runAction(button, async () => {
    throw new ApiError(500, { error: "internal_error", message: "x" });
  });
  assert.equal(button.disabled, false);
});

test("runAction tells a failure in red, in the admin's words, and the button comes back", async () => {
  const button = fakeButton("Delete");
  const notice = fakeNotice();

  await runAction(button, async () => {
    throw new ApiError(409, { error: "in_use", message: "the project has annotations or box decisions" });
  }, { notice, busyText: "…" });

  assert.equal(notice.events.length, 2);
  assert.deepEqual(notice.events[0], ["clear"]);
  const [what, text, isProblem] = notice.events[1];
  assert.equal(what, "say");
  assert.equal(isProblem, true);
  // the project's sentence for "in use", not the labels' ("em uso — não pode ser excluída") that errors.js has
  assert.ok(eitherLanguage("admin.error.in_use").includes(text), text);
  assert.deepEqual({ disabled: button.disabled, text: button.textContent }, { disabled: false, text: "Delete" });
});

test("runAction reads the project again after a 409 or a 404, before telling it: the screen was out of date", async () => {
  // 409: the project has work now (a Delete is refused). 404: somebody else deleted it.
  for (const [status, error] of [[409, "in_use"], [404, "unknown_project"]]) {
    const events = [];
    const notice = fakeNotice(events);

    await runAction(fakeButton(), async () => {
      throw new ApiError(status, { error, message: "the screen is not what is" });
    }, { notice, reload: async () => { events.push(["reload"]); } });

    assert.deepEqual(events.map(([what]) => what), ["clear", "reload", "say"], String(status));
  }
});

test("runAction does not read again after any other failure, nor after a success", async () => {
  let reloads = 0;
  const reload = async () => { reloads += 1; };

  for (const status of [0, 422, 500]) {
    await runAction(fakeButton(), async () => {
      throw new ApiError(status, { error: "x", message: "x" });
    }, { notice: fakeNotice(), reload });
  }
  await runAction(fakeButton(), async () => {}, { notice: fakeNotice(), reload });

  assert.equal(reloads, 0);
});

test("runAction still tells the failure when reading again fails too", async () => {
  const notice = fakeNotice();

  await runAction(fakeButton(), async () => {
    throw new ApiError(409, { error: "in_use", message: "it has work now" });
  }, { notice, reload: async () => { throw new ApiError(0, { error: "network", message: "down" }); } });

  assert.equal(notice.events.at(-1)[0], "say");
  assert.equal(notice.events.at(-1)[2], true);
});

test("runAction says nothing when the screen was left meanwhile: that is no failure", async () => {
  const controller = new AbortController();
  const notice = fakeNotice();

  await runAction(fakeButton(), async () => {
    controller.abort();
    throw new ApiError(0, { error: "network", message: "aborted" });
  }, { notice, signal: controller.signal });
  await runAction(fakeButton(), async () => {
    throw new DOMException("The operation was aborted.", "AbortError");
  }, { notice });

  assert.deepEqual(notice.events, [["clear"], ["clear"]]);
});
