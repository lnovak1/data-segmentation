/**
 * Tests for web/js/timing.js: how long the expert works, counted only while the page is in view.
 *
 * What they guard: the stopwatch (`ActiveClock`) counts only while it runs, so the time an iPad
 * spends asleep or in another app is not counted; the heartbeat sends, every 30 seconds while the
 * page is visible, the seconds counted since the one before, never more than 60 at once; what was
 * counted is sent when the page is hidden (it may never come back) and when the screen is left, and
 * nothing is left running afterwards. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { ActiveClock, HEARTBEAT_CAP_SECONDS, HEARTBEAT_MS, startHeartbeat } from "../../web/js/timing.js";
import { fakeDocument } from "./fake-canvas.mjs";
import { setGlobal } from "./helpers.mjs";

// --------------------------------------------------------------------------- the stopwatch

test("a clock counts the seconds since it was started", () => {
  const clock = new ActiveClock(1000);
  assert.equal(clock.running, true);
  assert.equal(clock.seconds(1000), 0);
  assert.equal(clock.seconds(4500), 3.5);
});

test("a paused clock stops counting, and a resumed one goes on from where it was", () => {
  const clock = new ActiveClock(0);
  clock.pause(3000);
  assert.equal(clock.running, false);
  assert.equal(clock.seconds(60_000), 3, "the minute while paused is not counted");
  clock.resume(60_000);
  assert.equal(clock.seconds(62_000), 5);
});

test("pausing a paused clock or resuming a running one changes nothing", () => {
  const clock = new ActiveClock(0);
  clock.resume(5000);                 // already running: it does not start again from 5 s
  assert.equal(clock.seconds(6000), 6);
  clock.pause(6000);
  clock.pause(9000);                  // already paused: the 3 s in between are not added
  assert.equal(clock.seconds(20_000), 6);
});

test("a clock made paused counts nothing until it is resumed", () => {
  const clock = new ActiveClock(0, false);
  assert.equal(clock.seconds(5000), 0);
  clock.resume(5000);
  assert.equal(clock.seconds(7000), 2);
});

// --------------------------------------------------------------------------- the heartbeat

/**
 * A heartbeat with stand-ins: a fake document (its visibility can change), the page's clock as a
 * number the test moves, and the timers of node:test. `advance(ms)` moves both together, a second
 * at a time, so that a timer due in the middle sees the clock at its own time; moving only
 * `time.now` is a page whose timers did not run (a frozen tab).
 */
function setup(t, { visibility = "visible" } = {}) {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const restoreDocument = fakeDocument(setGlobal);
  t.after(restoreDocument);
  globalThis.document.visibilityState = visibility;
  const time = { now: 0 };
  const sent = [];
  const stop = startHeartbeat({ send: (seconds) => sent.push(seconds), now: () => time.now });
  const advance = (ms) => {
    for (let left = ms; left > 0; left -= 1000) {
      const step = Math.min(left, 1000);
      time.now += step;
      t.mock.timers.tick(step);
    }
  };
  const setVisibility = (state) => {
    globalThis.document.visibilityState = state;
    globalThis.document.fire("visibilitychange");
  };
  return { sent, stop, advance, setVisibility, time };
}

test("every 30 seconds while the page is visible, the seconds since the last heartbeat are sent", (t) => {
  const { sent, advance } = setup(t);
  assert.equal(HEARTBEAT_MS, 30_000);
  advance(29_999);
  assert.deepEqual(sent, []);
  advance(1);
  assert.deepEqual(sent, [30]);
  advance(30_000);
  assert.deepEqual(sent, [30, 30]);
});

test("while the page is hidden nothing is sent or counted; what was counted goes out as it hides", (t) => {
  const { sent, advance, setVisibility } = setup(t);
  advance(10_000);
  setVisibility("hidden");
  assert.deepEqual(sent, [10], "the 10 s before hiding, at once: a hidden page may never come back");
  advance(100_000);                  // three ticks pass while hidden
  assert.deepEqual(sent, [10]);
  setVisibility("visible");          // at 110 s
  advance(10_000);                   // the tick at 120 s
  assert.deepEqual(sent, [10, 10], "only the 10 s since the page came back");
});

test("a heartbeat never sends more than 60 seconds", (t) => {
  const { sent, advance, time } = setup(t);
  assert.equal(HEARTBEAT_CAP_SECONDS, 60);
  time.now += 90_000;                // the page was frozen: 90 s passed and no timer ran
  advance(30_000);
  assert.deepEqual(sent, [60]);
});

test("leaving the screen sends what was counted since the last heartbeat, then nothing more", (t) => {
  const { sent, advance, stop } = setup(t);
  advance(45_000);
  assert.deepEqual(sent, [30]);
  stop();
  assert.deepEqual(sent, [30, 15]);
  advance(120_000);
  assert.deepEqual(sent, [30, 15], "no timer is left");
  assert.equal(globalThis.document.listenerCount(), 0, "and no listener");
});

test("a page that is hidden when the heartbeat starts counts nothing until it is shown", (t) => {
  const { sent, advance, setVisibility } = setup(t, { visibility: "hidden" });
  advance(60_000);
  assert.deepEqual(sent, []);
  setVisibility("visible");          // at 60 s
  advance(30_000);                   // the tick at 90 s
  assert.deepEqual(sent, [30]);
});

test("nothing is sent when no time was counted", (t) => {
  const { sent, advance, setVisibility } = setup(t);
  advance(30_000);
  setVisibility("hidden");           // just after a heartbeat: 0 s to send
  assert.deepEqual(sent, [30]);
});
