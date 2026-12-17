import type { Num } from "../types/api";

export const MINUS = "−";

/** Format a log value; null means log 0 = -infinity. */
export function fmtLog(v: Num | undefined, digits = 4): string {
  if (v === null || v === undefined) return `${MINUS}∞`;
  return fmtNum(v, digits);
}

export function fmtNum(v: Num | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const s = Math.abs(v) >= 1e5 || (Math.abs(v) > 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : v.toFixed(digits);
  return s.replace("-", MINUS);
}

/** KaTeX-safe number (uses \infty for null log values). */
export function texLog(v: Num | undefined, digits = 3): string {
  if (v === null || v === undefined) return "-\\infty";
  return v.toFixed(digits);
}

export function texNum(v: Num | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "\\text{undefined}";
  return v.toFixed(digits);
}

export function pct(v: Num | undefined, digits = 1): string {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

/** Plot-ready copy where null stays null (renders as a gap). */
export function col(rows: Num[][], j: number): (number | null)[] {
  return rows.map((r) => (r[j] === null ? null : r[j]));
}

export function range(n: number, start = 1): number[] {
  return Array.from({ length: n }, (_, i) => i + start);
}
