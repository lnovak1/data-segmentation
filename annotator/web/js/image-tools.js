/**
 * image-tools.js: two pieces of the image screen that build themselves from a few settings: the
 * toolbar of drawing mode and the panel of image adjustments.
 *
 * They are moved out of image-screen.js only to keep that file about what the screen *does*; what
 * they draw, and how, is unchanged. Each returns its element and a few functions to bring it up to
 * date; what their buttons do is given to them by the screen.
 */

import { t } from "./i18n.js";
import { ADJUSTMENT_LIMITS, NO_ADJUSTMENTS } from "./lut.js";
import { el } from "./ui.js";

/** The brush size slider: the width of the brush at full pressure, in picture pixels. */
const BRUSH_SIZES = { min: 2, max: 64, step: 1 };

// --------------------------------------------------------------------------- the drawing toolbar

/**
 * The buttons of drawing mode: the three tools, the brush size, Undo, Redo, Cancel and Finish.
 * (Hidden to begin with: the screen opens idle.)
 *
 * @param {number} size the brush size to start with
 * @param {object} actions what the buttons do
 * @param {(tool: "brush" | "lasso" | "eraser") => void} actions.onTool
 * @param {(size: number) => void} actions.onSize called on every movement of the size slider
 * @param {() => void} actions.onUndo
 * @param {() => void} actions.onRedo
 * @param {() => void} actions.onCancel
 * @param {() => void} actions.onFinish
 * @returns {{element: HTMLElement, showTool: (tool: string) => void,
 *   showHistory: (canUndo: boolean, canRedo: boolean) => void}} the toolbar, and how to show which
 *   tool is in use and whether Undo and Redo can be used
 */
export function drawingToolbar(size, { onTool, onSize, onUndo, onRedo, onCancel, onFinish }) {
  // (written out, not built from the tool's name, so that the test which reads this file for calls
  // of t() sees every key)
  const names = { brush: t("draw.brush"), lasso: t("draw.lasso"), eraser: t("draw.eraser") };
  const toolButtons = Object.entries(names).map(([tool, name]) =>
    el("button", { class: "btn", type: "button", "aria-pressed": "false", "data-tool": tool, onclick: () => onTool(tool) },
      name));

  const output = el("output", { class: "size-value" }, t("draw.sizeValue", { size }));
  // (min, max and step come before value: a value is held to the range that is set when it is set)
  const slider = el("input", {
    type: "range",
    min: BRUSH_SIZES.min,
    max: BRUSH_SIZES.max,
    step: BRUSH_SIZES.step,
    value: size,
    oninput: () => {
      output.textContent = t("draw.sizeValue", { size: slider.value });
      onSize(Number(slider.value));
    },
  });

  const undo = el("button", { class: "btn", type: "button", disabled: true, onclick: onUndo }, t("draw.undo"));
  const redo = el("button", { class: "btn", type: "button", disabled: true, onclick: onRedo }, t("draw.redo"));

  const element = el("div", { class: "draw-tools", role: "toolbar", "aria-label": t("draw.tools"), hidden: true },
    el("div", { class: "toolbar-group" },
      toolButtons,
      el("label", { class: "size-control" }, el("span", {}, t("draw.size")), slider, output)),
    el("div", { class: "toolbar-group" }, undo, redo),
    el("div", { class: "toolbar-group" },
      el("button", { class: "btn", type: "button", onclick: onCancel }, t("draw.cancel")),
      el("button", { class: "btn btn-primary", type: "button", onclick: onFinish }, t("draw.finish"))));

  return {
    element,
    showTool(tool) {
      for (const button of toolButtons) button.setAttribute("aria-pressed", String(button.dataset.tool === tool));
      slider.disabled = tool === "lasso";      // the lasso has no width
    },
    showHistory(canUndo, canRedo) {
      undo.disabled = !canUndo;
      redo.disabled = !canRedo;
    },
  };
}

// --------------------------------------------------------------------------- the adjustments

/** How each setting is written next to its slider. */
const WRITE = {
  brightness: (value) => (value > 0 ? "+" : "") + value.toFixed(2),
  contrast: (value) => value.toFixed(2),
  gamma: (value) => value.toFixed(2),
};

/**
 * The panel with the sliders and the invert switch.
 *
 * Each slider covers the range of lut.js (`ADJUSTMENT_LIMITS`) and reports every movement as it
 * happens (`input`, not `change`, which comes only when the finger lets go); the viewer waits for
 * the movement to stop before it does the work. "Invert" is a button that stays pressed while it is
 * on. "Reset" puts everything back to neutral.
 *
 * @param {{brightness: number, contrast: number, gamma: number, invert: boolean}} initial
 * @param {(adjustments: {brightness: number, contrast: number, gamma: number, invert: boolean}) => void} onChange
 *   called with the full set of adjustments each time one of them changes
 * @returns {{panel: HTMLElement}} the panel (hidden to begin with)
 */
export function adjustmentsPanel(initial, onChange) {
  const current = { ...initial };
  const sliders = {};

  const changed = () => onChange({ ...current });

  // (written out, not built as "image." plus the name of the setting, so that the test which reads
  // this file for calls of t() sees every key and catches a misspelling)
  const labels = {
    brightness: t("image.brightness"),
    contrast: t("image.contrast"),
    gamma: t("image.gamma"),
  };

  const rows = Object.keys(WRITE).map((name) => {
    const limits = ADJUSTMENT_LIMITS[name];
    const output = el("output", { class: "adjust-value" }, WRITE[name](current[name]));
    // (min, max and step come before value: a value is held to the range that is set when it is set)
    const input = el("input", {
      type: "range",
      min: limits.min,
      max: limits.max,
      step: limits.step,
      value: current[name],
      oninput: () => {
        current[name] = Number(input.value);
        output.textContent = WRITE[name](current[name]);
        changed();
      },
    });
    sliders[name] = { input, output };
    return el("label", { class: "adjust-row" }, el("span", {}, labels[name]), input, output);
  });

  // a switch that stays pressed while it is on (a button, for a target as large as the others)
  const invert = el("button", {
    class: "btn",
    type: "button",
    "aria-pressed": String(current.invert),
    onclick: () => {
      current.invert = !current.invert;
      invert.setAttribute("aria-pressed", String(current.invert));
      changed();
    },
  }, t("image.invert"));

  const reset = el("button", {
    class: "btn",
    type: "button",
    onclick: () => {
      Object.assign(current, NO_ADJUSTMENTS);
      for (const [name, { input, output }] of Object.entries(sliders)) {
        input.value = current[name];
        output.textContent = WRITE[name](current[name]);
      }
      invert.setAttribute("aria-pressed", String(current.invert));
      changed();
    },
  }, t("image.resetAdjustments"));

  const panel = el("section", { class: "adjust-panel", id: "adjust-panel", hidden: true, "aria-label": t("image.adjustments") },
    rows,
    el("div", { class: "adjust-footer" }, invert, reset));

  return { panel };
}
