/**
 * timing.js: how long the expert works, counted only while the page is in view.
 *
 * Two times are kept for the study (how long does an annotation take?):
 *
 *  - **per annotation**, `active_seconds`: from "Draw" (or "Edit drawing") to "Save", the drawing
 *    and the labelling together. The drawing session (drawing-session.js) measures it with an
 *    `ActiveClock` and sends it with the drawing;
 *  - **per image**: the time the image screen is open. The screen sends a *heartbeat* to the server
 *    every 30 seconds, `POST .../images/{i}/heartbeat {seconds}`, and the server adds the seconds up
 *    (`startHeartbeat`).
 *
 * In both, **the time the page is not in view is not counted**: the iPad asleep, another app in
 * front, the tab in the background. The browser tells the page with the `visibilitychange` event
 * (`document.visibilityState` is then "hidden" or "visible"), and the clock is paused and resumed
 * with it. A coffee break with the iPad locked is not "time spent on the image".
 *
 * The times are read from a monotonic clock in milliseconds, `performance.now()`, which only goes
 * forward (the time of day can jump when the iPad sets its clock). The functions are given `now`
 * so that the tests can move time themselves (tests/js/timing.test.mjs).
 */

/** A heartbeat is sent this often (milliseconds) while the page is visible... */
export const HEARTBEAT_MS = 30_000;

/**
 * ...and says at most this many seconds. A page whose timers were held back (Safari freezes a
 * page it is not showing, and its timers fire late, all at once) does not report the gap as work.
 */
export const HEARTBEAT_CAP_SECONDS = 60;

/**
 * A stopwatch that can be paused: it adds up the time while it runs.
 *
 *     const clock = new ActiveClock(performance.now());      // running from now
 *     clock.pause(performance.now());                         // the page is hidden
 *     clock.resume(performance.now());                        // ...and visible again
 *     clock.seconds(performance.now());                       // the time it ran, in seconds
 *
 * Every method is told the time (`now`, in milliseconds), so the class itself reads no clock.
 */
export class ActiveClock {
  #seconds = 0;      // the time counted until the last pause
  #since = null;     // when it was last started, while it runs; null while it is paused

  /**
   * @param {number} now milliseconds
   * @param {boolean} [running] whether it starts running (default) or paused
   */
  constructor(now, running = true) {
    if (running) this.#since = now;
  }

  /** Whether it is running. */
  get running() {
    return this.#since !== null;
  }

  /** Stop counting (a clock that is paused already stays as it is). */
  pause(now) {
    if (this.#since === null) return;
    this.#seconds += (now - this.#since) / 1000;
    this.#since = null;
  }

  /** Go on counting (a clock that is running already stays as it is). */
  resume(now) {
    if (this.#since === null) this.#since = now;
  }

  /**
   * The seconds it has run, up to `now`.
   *
   * @param {number} now milliseconds
   * @returns {number}
   */
  seconds(now) {
    return this.#seconds + (this.#since === null ? 0 : (now - this.#since) / 1000);
  }
}

/**
 * Send the time spent on the image to the server, a little at a time.
 *
 * Every `HEARTBEAT_MS` while the page is visible, `send(seconds)` is called with the seconds the
 * page was in view since the last heartbeat, at most `HEARTBEAT_CAP_SECONDS`. When the page is
 * hidden, what was counted so far is sent at once (a hidden page may be closed by the system and
 * never come back), and the counting stops until it is visible again. Nothing is sent for zero
 * seconds.
 *
 * @param {object} options
 * @param {(seconds: number) => void} options.send sends one heartbeat (the image screen posts it)
 * @param {{visibilityState: string, addEventListener: Function, removeEventListener: Function}}
 *   [options.document] the page's document (default: the real one)
 * @param {() => number} [options.now] the clock, in milliseconds (default `performance.now()`)
 * @returns {() => void} stops it, when the screen is left: what was counted since the last
 *   heartbeat is sent, and the timer and the listener are removed
 */
export function startHeartbeat({ send, document = globalThis.document, now = () => performance.now() }) {
  const clock = new ActiveClock(now(), document.visibilityState !== "hidden");
  let counted = 0;      // the clock's reading at the last heartbeat

  /** Send the seconds counted since the last heartbeat, if there are any. */
  function beat() {
    const reading = clock.seconds(now());
    const seconds = Math.min(reading - counted, HEARTBEAT_CAP_SECONDS);
    counted = reading;
    if (seconds > 0) send(seconds);
  }

  const timer = setInterval(() => {
    if (document.visibilityState === "visible") beat();
  }, HEARTBEAT_MS);

  const onVisibilityChange = () => {
    if (document.visibilityState === "hidden") {
      clock.pause(now());
      beat();
    } else {
      clock.resume(now());
    }
  };
  document.addEventListener("visibilitychange", onVisibilityChange);

  return function stop() {
    clearInterval(timer);
    document.removeEventListener("visibilitychange", onVisibilityChange);
    clock.pause(now());
    beat();
  };
}
