import { describe, expect, it } from "vitest";
import { lseTex } from "./Recurrence";

describe("lseTex", () => {
  it("computes max-shifted log-sum-exp with -inf entries", () => {
    const r = lseTex([-1000, null, -1001]);
    expect(r.value).toBeCloseTo(-1000 + Math.log1p(Math.exp(-1)), 12);
    expect(r.tex).toContain("0 +");
  });
  it("returns -inf when all terms are -inf", () => {
    expect(lseTex([null, null]).value).toBeNull();
  });
});
