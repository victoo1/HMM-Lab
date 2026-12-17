import { describe, expect, it } from "vitest";
import { clampSelection, isComputed, moveSelection, tracebackVisible, windowStartFor } from "./selection";

describe("canonical selection", () => {
  it("clamps into the grid", () => {
    expect(clampSelection({ t: 0, state: 5 }, 12, 2)).toEqual({ t: 1, state: 1 });
    expect(clampSelection({ t: 40, state: -1 }, 12, 2)).toEqual({ t: 12, state: 0 });
  });
  it("moves with arrow keys and ignores other keys", () => {
    const s = { t: 3, state: 0 };
    expect(moveSelection(s, "ArrowRight", 5, 2)).toEqual({ t: 4, state: 0 });
    expect(moveSelection(s, "ArrowDown", 5, 2)).toEqual({ t: 3, state: 1 });
    expect(moveSelection({ t: 5, state: 1 }, "ArrowRight", 5, 2)).toEqual({ t: 5, state: 1 });
    expect(moveSelection(s, "End", 5, 2)).toEqual({ t: 5, state: 0 });
    expect(moveSelection(s, "a", 5, 2)).toBeNull();
  });
  it("keeps the window when possible and shifts minimally otherwise", () => {
    expect(windowStartFor(10, 100, 1)).toBe(1);
    expect(windowStartFor(31, 100, 1)).toBe(2);
    expect(windowStartFor(5, 100, 20)).toBe(5);
    expect(windowStartFor(100, 100, 1)).toBe(71);
    expect(windowStartFor(3, 12, 1)).toBe(1);
  });
  it("tracks stepping direction per view", () => {
    expect(isComputed("forward", 3, 2, 5)).toBe(false);
    expect(isComputed("forward", 2, 2, 5)).toBe(true);
    expect(isComputed("backward", 3, 4, 5)).toBe(false);
    expect(isComputed("backward", 4, 4, 5)).toBe(true);
    expect(isComputed("viterbi", 5, null, 5)).toBe(true);
    expect(tracebackVisible(2, 3)).toBe(false);
    expect(tracebackVisible(3, 3)).toBe(true);
  });
});
