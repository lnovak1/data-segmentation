/**
 * Tests for web/js/modes.js: the mode machine of the image screen (idle, drawing, labeling).
 *
 * What they guard is the table of the design, row by row, and the rule under it: an event that
 * the table does not list in a mode changes nothing and asks for nothing. That rule is what keeps
 * the global constraint "only the Pencil paints, and only in drawing mode": a Pencil touch in idle
 * or while the label picker is open must never come back as "paint". Run them with
 * `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { initialState, transition } from "../../web/js/modes.js";

/** Send several events one after the other; returns the last state and every effect, in order. */
function run(events, state = initialState) {
  const effects = [];
  for (const event of events) {
    const result = transition(state, event);
    state = result.state;
    effects.push(...result.effects);
  }
  return { state, effects };
}

// --------------------------------------------------------------------------- the brief's tests

test("finish with an empty mask stays in drawing and warns", () => {
  const r = transition({ mode: "drawing" }, { type: "FINISH", maskEmpty: true });
  assert.equal(r.state.mode, "drawing");
  assert.deepEqual(r.effects, ["warn-empty"]);
});

test("full cycle emits save", () => {
  const { state, effects } = run([
    { type: "DRAW" },
    { type: "FINISH", maskEmpty: false },
    { type: "LABEL_CHOSEN", labelId: 7, unsure: false },
  ]);
  assert.equal(state.mode, "idle");
  assert.deepEqual(effects, [
    "start-new",
    "open-picker",
    { type: "save", annotationId: null, labelId: 7, unsure: false },
  ]);
});

test("cancel from labeling returns to drawing", () => {
  const { state, effects } = run([{ type: "DRAW" }, { type: "FINISH", maskEmpty: false }, { type: "CANCEL" }]);
  assert.equal(state.mode, "drawing");
  assert.deepEqual(effects, ["start-new", "open-picker"], "going back to the drawing asks for nothing more");
});

test("pen down in idle never paints; pen tap selects", () => {
  const down = transition(initialState, { type: "PEN_DOWN" });
  assert.equal(down.state.mode, "idle");
  assert.deepEqual(down.effects, []);

  const tap = transition(initialState, { type: "PEN_TAP", x: 120.5, y: 33 });
  assert.equal(tap.state.mode, "idle");
  assert.deepEqual(tap.effects, [{ type: "select-at", x: 120.5, y: 33 }]);
});

// --------------------------------------------------------------------------- the other rows

test("the machine starts idle, with no annotation", () => {
  assert.deepEqual(initialState, { mode: "idle", annotationId: null });
});

test("Draw starts a new drawing", () => {
  const r = transition(initialState, { type: "DRAW" });
  assert.deepEqual(r.state, { mode: "drawing", annotationId: null });
  assert.deepEqual(r.effects, ["start-new"]);
});

test("Edit starts drawing on that annotation, and the annotation is carried through to the save", () => {
  const edit = transition(initialState, { type: "EDIT", annotationId: 12 });
  assert.deepEqual(edit.state, { mode: "drawing", annotationId: 12 });
  assert.deepEqual(edit.effects, [{ type: "start-edit", annotationId: 12 }]);

  const { state, effects } = run([
    { type: "FINISH", maskEmpty: false },
    { type: "CANCEL" },                                   // back to the drawing for a moment...
    { type: "FINISH", maskEmpty: false },                 // ...and finished again
    { type: "LABEL_CHOSEN", labelId: 3, unsure: true },
  ], edit.state);
  assert.deepEqual(state, { mode: "idle", annotationId: null }, "after the save the machine forgets the annotation");
  assert.deepEqual(effects.at(-1), { type: "save", annotationId: 12, labelId: 3, unsure: true });
});

test("finish with something drawn opens the label picker", () => {
  const r = transition({ mode: "drawing", annotationId: null }, { type: "FINISH", maskEmpty: false });
  assert.deepEqual(r.state, { mode: "labeling", annotationId: null });
  assert.deepEqual(r.effects, ["open-picker"]);
});

test("finish without a plain true or false about the mask changes nothing", () => {
  // Only maskEmpty === false opens the picker and only true warns: a caller that forgot to say, or
  // said it some other way, must not send an empty drawing on to be labelled.
  const drawing = { mode: "drawing", annotationId: null };
  for (const maskEmpty of [undefined, null, 0, 1, "", "false", "no"]) {
    const r = transition(drawing, { type: "FINISH", maskEmpty });
    assert.equal(r.state, drawing, `maskEmpty ${JSON.stringify(maskEmpty)}`);
    assert.deepEqual(r.effects, [], `maskEmpty ${JSON.stringify(maskEmpty)}`);
  }
  assert.deepEqual(transition(drawing, { type: "FINISH" }).effects, [], "maskEmpty not given at all");
});

test("cancel while drawing throws the drawing away and goes back to idle", () => {
  const r = transition({ mode: "drawing", annotationId: 4 }, { type: "CANCEL" });
  assert.deepEqual(r.state, { mode: "idle", annotationId: null });
  assert.deepEqual(r.effects, ["discard"]);
});

test("a save that failed goes back to drawing the same annotation, asking for nothing (the layer still holds it)", () => {
  // The machine is idle while the drawing is being saved; it forgot the annotation at LABEL_CHOSEN,
  // so the event says which one it was (null: a new one).
  const edited = transition(initialState, { type: "SAVE_FAILED", annotationId: 12 });
  assert.deepEqual(edited.state, { mode: "drawing", annotationId: 12 });
  assert.deepEqual(edited.effects, [], "no start-new or start-edit: those would clear the drawing");

  const fresh = transition(initialState, { type: "SAVE_FAILED", annotationId: null });
  assert.deepEqual(fresh.state, { mode: "drawing", annotationId: null });
  assert.deepEqual(transition(initialState, { type: "SAVE_FAILED" }).state, { mode: "drawing", annotationId: null });
});

test("a failed save means nothing while drawing or labeling", () => {
  for (const mode of ["drawing", "labeling"]) {
    const state = { mode, annotationId: 3 };
    const r = transition(state, { type: "SAVE_FAILED", annotationId: 7 });
    assert.equal(r.state, state, mode);
    assert.deepEqual(r.effects, [], mode);
  }
});

test("the Pencil paints in drawing mode", () => {
  const drawing = { mode: "drawing", annotationId: null };
  const r = transition(drawing, { type: "PEN_DOWN" });
  assert.equal(r.state, drawing, "painting does not change the mode");
  assert.deepEqual(r.effects, ["paint"]);
});

// --------------------------------------------------------------------------- what is not in the table

test("the Pencil does not paint while the label picker is open, and a tap there selects nothing", () => {
  const labeling = { mode: "labeling", annotationId: null };
  for (const event of [{ type: "PEN_DOWN" }, { type: "PEN_TAP", x: 1, y: 2 }]) {
    const r = transition(labeling, event);
    assert.equal(r.state, labeling, event.type);
    assert.deepEqual(r.effects, [], event.type);
  }
});

test("a Pencil tap while drawing selects nothing (the touch itself painted a dot)", () => {
  const drawing = { mode: "drawing", annotationId: null };
  const r = transition(drawing, { type: "PEN_TAP", x: 5, y: 5 });
  assert.equal(r.state, drawing);
  assert.deepEqual(r.effects, []);
});

test("every pair the table does not list leaves the state as it is and asks for nothing", () => {
  const unlisted = {
    idle: ["FINISH", "CANCEL", "LABEL_CHOSEN"],
    drawing: ["DRAW", "EDIT", "LABEL_CHOSEN", "PEN_TAP"],
    labeling: ["DRAW", "EDIT", "FINISH", "PEN_DOWN", "PEN_TAP"],
  };
  for (const [mode, types] of Object.entries(unlisted)) {
    const state = { mode, annotationId: 9 };
    for (const type of types) {
      const r = transition(state, { type, annotationId: 1, maskEmpty: false, labelId: 2, unsure: false, x: 0, y: 0 });
      assert.equal(r.state, state, `${mode} + ${type} must keep the state`);
      assert.deepEqual(r.effects, [], `${mode} + ${type} must ask for nothing`);
    }
  }
});

test("an event or a mode that does not exist changes nothing, even one named like a property of every object", () => {
  for (const type of ["SAVE", "", "toString", "constructor", "__proto__", undefined]) {
    const r = transition(initialState, { type });
    assert.equal(r.state, initialState, String(type));
    assert.deepEqual(r.effects, [], String(type));
  }
  const odd = { mode: "toString", annotationId: null };
  assert.deepEqual(transition(odd, { type: "DRAW" }), { state: odd, effects: [] });
});

test("transition never changes the state it is given", () => {
  const drawing = Object.freeze({ mode: "drawing", annotationId: 5 });
  assert.doesNotThrow(() => {
    run([{ type: "FINISH", maskEmpty: false }, { type: "CANCEL" }, { type: "CANCEL" }], drawing);
  });
  assert.deepEqual(drawing, { mode: "drawing", annotationId: 5 });
  assert.ok(Object.isFrozen(initialState), "the start is shared by every screen, so it cannot be changed");
});
