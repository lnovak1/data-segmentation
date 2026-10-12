/**
 * Tests for web/js/image-screen.js: the parts of the image screen that need no browser.
 *
 * The screen itself is made of page elements and is checked in a browser. What is tested here are
 * the guards that keep iPad Safari from zooming the page: `viewport` "user-scalable=no" is ignored
 * by iOS, so the stage itself must refuse the pinch and the double tap, the whole page must refuse
 * a pinch while the screen is shown (one that starts on the toolbar or the panel too), and both
 * must stop refusing when the screen is left (a listener forgotten on a screen that is gone is a
 * leak). Run the tests with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { blockPageGestures, blockPageZoom } from "../../web/js/image-screen.js";

/** An element for the guard to listen on: it keeps the listeners and plays events to them. */
function fakeStage() {
  const listeners = [];
  return {
    addEventListener: (type, handler, options) => listeners.push({ type, handler, options }),
    removeEventListener(type, handler) {
      const index = listeners.findIndex((listener) => listener.type === type && listener.handler === handler);
      if (index !== -1) listeners.splice(index, 1);
    },
    listeners,
    send(type, fields = {}) {
      const event = { type, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...fields };
      for (const listener of listeners.filter((l) => l.type === type)) listener.handler(event);
      return event;
    },
  };
}

test("Safari's own pinch gestures are refused on the stage", () => {
  const stage = fakeStage();
  blockPageZoom(stage);

  for (const type of ["gesturestart", "gesturechange", "gestureend"]) {
    assert.equal(stage.send(type).defaultPrevented, true, type);
  }
});

test("a second tap within 300 ms of the first is refused, so the page cannot zoom on a double tap", () => {
  const stage = fakeStage();
  blockPageZoom(stage);

  assert.equal(stage.send("touchend", { timeStamp: 1000 }).defaultPrevented, false, "the first tap");
  assert.equal(stage.send("touchend", { timeStamp: 1200 }).defaultPrevented, true, "the second one, 200 ms later");
  assert.equal(stage.send("touchend", { timeStamp: 1600 }).defaultPrevented, false, "400 ms after the one before");
});

test("a tap soon after the page was opened is not mistaken for a second tap", () => {
  const stage = fakeStage();
  blockPageZoom(stage);
  assert.equal(stage.send("touchend", { timeStamp: 50 }).defaultPrevented, false);
});

test("the listeners are not passive, because a passive listener cannot refuse anything", () => {
  const stage = fakeStage();
  blockPageZoom(stage);

  assert.ok(stage.listeners.length >= 4);
  for (const listener of stage.listeners) {
    assert.equal(listener.options?.passive, false, listener.type);
  }
});

test("leaving the screen removes every one of them", () => {
  const stage = fakeStage();
  const stop = blockPageZoom(stage);

  stop();

  assert.equal(stage.listeners.length, 0);
  assert.equal(stage.send("gesturestart").defaultPrevented, false);
});

// --------------------------------------------------------------------------- the whole page

test("a pinch is refused on the whole page, so one that starts on the toolbar or the panel cannot zoom it", () => {
  const page = fakeStage();      // the document, which every gesture of the page reaches
  blockPageGestures(page);

  for (const type of ["gesturestart", "gesturechange", "gestureend"]) {
    assert.equal(page.send(type).defaultPrevented, true, type);
  }
});

test("on the whole page the taps are left alone: a button tapped twice quickly gets both taps", () => {
  // Refusing the second of two quick taps (as the stage does) would swallow the second tap of
  // "Next box" tapped twice; app.css takes the double-tap zoom away from the buttons instead.
  const page = fakeStage();
  blockPageGestures(page);

  assert.equal(page.send("touchend", { timeStamp: 1000 }).defaultPrevented, false, "the first tap");
  assert.equal(page.send("touchend", { timeStamp: 1200 }).defaultPrevented, false, "the second, 200 ms later");
});

test("the page's listeners are not passive, and leaving the screen removes them", () => {
  const page = fakeStage();
  const stop = blockPageGestures(page);
  assert.equal(page.listeners.length, 3);
  for (const listener of page.listeners) assert.equal(listener.options?.passive, false, listener.type);

  stop();

  assert.equal(page.listeners.length, 0);
  assert.equal(page.send("gesturestart").defaultPrevented, false);
});
