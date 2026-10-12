/**
 * modes.js: the modes of the image screen, and what makes it go from one to another.
 *
 * The expert is always in one of three modes:
 *
 *  - **idle**: looking at the picture. Fingers move and zoom it; a tap of the Pencil selects
 *    what is under it; the Pencil never paints.
 *  - **drawing**: an annotation is being drawn. The Pencil paints (brush, lasso, eraser).
 *  - **labeling**: the drawing is finished and the label picker is open.
 *
 * This file is a *state machine* written as one plain function: `transition(state, event)` takes
 * the state the screen is in and something that happened (the person tapped "Draw", the Pencil
 * touched the glass...) and gives back the next state and a list of **effects**: what the screen
 * must now do ("start-new": begin an empty drawing; "paint": hand the touch to the brush; ...).
 * The function does nothing itself: it never touches the page, the canvas or the server. That is
 * what makes the rules easy to read and to test (tests/js/modes.test.mjs), and image-screen.js
 * is where the effects are carried out.
 *
 * A state is `{mode, annotationId}`: `annotationId` is the annotation being drawn again (after
 * "Edit drawing"), or null for a new one. The events are objects with a `type`:
 *
 *     {type: "DRAW"}                              {type: "EDIT", annotationId}
 *     {type: "FINISH", maskEmpty}                 {type: "CANCEL"}
 *     {type: "LABEL_CHOSEN", labelId, unsure}     {type: "PEN_DOWN"}
 *     {type: "PEN_TAP", x, y}                     {type: "SAVE_FAILED", annotationId}
 *
 * The table below is the whole of the rules (`TRANSITIONS` is the same table, in code). A pair of
 * mode and event that is not in it changes nothing and asks for nothing: that is how "the Pencil
 * paints only in drawing mode" holds, since "paint" is asked for in one row only. FINISH is strict
 * in the same way: `maskEmpty` must be `true` or `false`; anything else (a caller that forgot to
 * say) is not in the table.
 *
 * | From     | Event                       | To       | Effects                                       |
 * |----------|-----------------------------|----------|-----------------------------------------------|
 * | idle     | DRAW                        | drawing  | "start-new"                                   |
 * | idle     | EDIT                        | drawing  | {type: "start-edit", annotationId}            |
 * | drawing  | FINISH, maskEmpty === true  | drawing  | "warn-empty"                                  |
 * | drawing  | FINISH, maskEmpty === false | labeling | "open-picker"                                 |
 * | drawing  | CANCEL                      | idle     | "discard"                                     |
 * | labeling | CANCEL                      | drawing  | none                                          |
 * | labeling | LABEL_CHOSEN                | idle     | {type: "save", annotationId, labelId, unsure} |
 * | drawing  | PEN_DOWN                    | drawing  | "paint"                                       |
 * | idle     | PEN_DOWN                    | idle     | none                                          |
 * | idle     | PEN_TAP                     | idle     | {type: "select-at", x, y}                     |
 * | idle     | SAVE_FAILED                 | drawing  | none                                          |
 *
 * The last row is the way back when a save fails. A label is chosen, the machine goes idle and the
 * drawing is sent to the server ("save"); the drawing layer still holds it until the server says
 * that it is kept. If the server refuses it (or cannot be reached), the expert goes back to drawing
 * that same annotation, with the drawing as it was. The event says which annotation it was, since
 * the machine forgot it on the way to idle. No effect: "start-new" or "start-edit" would clear the
 * drawing, which is exactly what must not happen.
 */

/** Where every image screen starts: looking, with no annotation in hand. Frozen: it is shared. */
export const initialState = Object.freeze({ mode: "idle", annotationId: null });

/** Stay in the same state (the very same object), asking for these effects. */
function stay(state, ...effects) {
  return { state, effects };
}

/** Go to a new state, asking for these effects. */
function goTo(mode, annotationId, ...effects) {
  return { state: { mode, annotationId }, effects };
}

/**
 * The table of the rules: TRANSITIONS[mode][event type] is a function of the state and the event
 * that gives `{state, effects}`. (Objects with no prototype, so that an event called "toString"
 * finds nothing here instead of a function every object has.)
 */
const TRANSITIONS = rules({
  idle: {
    DRAW: () => goTo("drawing", null, "start-new"),
    EDIT: (state, event) =>
      goTo("drawing", event.annotationId, { type: "start-edit", annotationId: event.annotationId }),
    PEN_DOWN: (state) => stay(state),      // the Pencil never paints outside drawing mode
    PEN_TAP: (state, event) => stay(state, { type: "select-at", x: event.x, y: event.y }),
    SAVE_FAILED: (state, event) => goTo("drawing", event.annotationId ?? null),
  },
  drawing: {
    // Strict: only a plain true or false counts. Anything else (a caller that forgot to say) is
    // not in the table, so it changes nothing.
    FINISH: (state, event) => {
      if (event.maskEmpty === true) return stay(state, "warn-empty");
      if (event.maskEmpty === false) return goTo("labeling", state.annotationId ?? null, "open-picker");
      return stay(state);
    },
    CANCEL: () => goTo("idle", null, "discard"),
    PEN_DOWN: (state) => stay(state, "paint"),
  },
  labeling: {
    CANCEL: (state) => goTo("drawing", state.annotationId ?? null),
    LABEL_CHOSEN: (state, event) => goTo("idle", null, {
      type: "save",
      annotationId: state.annotationId ?? null,
      labelId: event.labelId,
      unsure: event.unsure,
    }),
  },
});

/** Copy a table of tables into objects without a prototype. */
function rules(table) {
  const copy = Object.create(null);
  for (const [mode, events] of Object.entries(table)) {
    copy[mode] = Object.assign(Object.create(null), events);
  }
  return copy;
}

/**
 * The next state, and what the screen must do, after `event` happens in `state`.
 *
 * @param {{mode: "idle" | "drawing" | "labeling", annotationId?: number | null}} state
 * @param {{type: string, [field: string]: unknown}} event
 * @returns {{state: {mode: string, annotationId: number | null}, effects: Array<string | {type: string}>}}
 *   `state` is the very object given when nothing changes; `effects` is empty when nothing is to be done.
 *   An effect is a text ("paint") or, when it carries values, an object with a `type`.
 */
export function transition(state, event) {
  const rule = TRANSITIONS[state?.mode]?.[event?.type];
  return rule === undefined ? stay(state) : rule(state, event);
}
