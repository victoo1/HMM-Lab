// Canonical (time, state) selection shared by trellis, table, plots and formulas.
export type View = "forward" | "backward" | "smoothing" | "viterbi";

export interface Selection {
  t: number; // UI time, 1..T
  state: number; // 0..K-1
}

export const WINDOW = 30;

export function clampSelection(sel: Selection, T: number, K: number): Selection {
  return { t: Math.min(Math.max(1, Math.round(sel.t)), Math.max(1, T)), state: Math.min(Math.max(0, sel.state), K - 1) };
}

/** Arrow-key navigation over the trellis grid. Returns null for keys it does not handle. */
export function moveSelection(sel: Selection, key: string, T: number, K: number): Selection | null {
  switch (key) {
    case "ArrowLeft":
      return clampSelection({ ...sel, t: sel.t - 1 }, T, K);
    case "ArrowRight":
      return clampSelection({ ...sel, t: sel.t + 1 }, T, K);
    case "ArrowUp":
      return clampSelection({ ...sel, state: sel.state - 1 }, T, K);
    case "ArrowDown":
      return clampSelection({ ...sel, state: sel.state + 1 }, T, K);
    case "Home":
      return { ...sel, t: 1 };
    case "End":
      return { ...sel, t: T };
    default:
      return null;
  }
}

/** First UI time of a window of at most WINDOW times that contains t, keeping the current window if possible. */
export function windowStartFor(t: number, T: number, current: number): number {
  const maxStart = Math.max(1, T - WINDOW + 1);
  if (t >= current && t < current + WINDOW) return Math.min(current, maxStart);
  if (t < current) return Math.max(1, t);
  return Math.min(maxStart, t - WINDOW + 1);
}

/**
 * Stepping progress: which times are already computed when a recursion is shown step by step.
 * Forward and Viterbi fill 1..k; Backward fills k..T (computed in reverse).
 */
export function isComputed(view: View, t: number, step: number | null, T: number): boolean {
  if (step === null) return true;
  if (view === "backward") return t >= step;
  if (view === "smoothing") return true;
  return t <= Math.min(step, T);
}

/** Viterbi traceback progress: decoded states revealed for times >= r. */
export function tracebackVisible(t: number, r: number | null): boolean {
  return r === null || t >= r;
}
