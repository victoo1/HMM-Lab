import { describe, expect, it } from "vitest";
import { parseCsv } from "./csv";

describe("CSV upload parsing", () => {
  it("preserves row order and reads optional columns", () => {
    const r = parseCsv("observation,covariate\n1,0.5\n0,-1.25\n1,2\n");
    expect(r.obs).toEqual([1, 0, 1]);
    expect(r.covariate).toEqual([0.5, -1.25, 2]);
    expect(r.states).toBeNull();
    expect(r.warnings[0]).toMatch(/last row/);
  });
  it("accepts header case, BOM, CRLF and quoted cells", () => {
    const r = parseCsv('﻿"Observation"\r\n"0"\r\n1\r\n');
    expect(r.obs).toEqual([0, 1]);
    expect(r.covariate).toBeNull();
  });
  it("rejects bad values with row numbers", () => {
    expect(() => parseCsv("observation\n0\n2\n")).toThrow(/Row 3/);
    expect(() => parseCsv("observation,covariate\n0,abc\n")).toThrow(/covariate must be a finite number/);
    expect(() => parseCsv("observation,covariate\n0,\n")).toThrow(/finite/);
    expect(() => parseCsv("obs\n0\n")).toThrow(/observation/);
    expect(() => parseCsv("observation\n")).toThrow(/at least one data row/);
    expect(() => parseCsv("observation,covariate\n0\n")).toThrow(/expected 2 values/);
  });
  it("validates optional supplied states", () => {
    expect(parseCsv("observation,state\n0,1\n1,0\n").states).toEqual([1, 0]);
    expect(() => parseCsv("observation,state\n0,2\n")).toThrow(/state must be 0 or 1/);
  });
});
