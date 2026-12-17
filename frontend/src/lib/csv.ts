// Local CSV parsing for Lab 1 uploads. Only validated numeric arrays go to the server.
export interface ParsedCsv {
  obs: number[];
  covariate: number[] | null;
  states: number[] | null;
  warnings: string[];
}

export const MAX_UPLOAD_ROWS = 5000;
export const MAX_UPLOAD_BYTES = 1_000_000;

function splitLine(line: string): string[] {
  return line.split(",").map((c) => c.trim().replace(/^"(.*)"$/, "$1"));
}

export function parseCsv(text: string): ParsedCsv {
  if (text.length > MAX_UPLOAD_BYTES) throw new Error(`File is larger than ${MAX_UPLOAD_BYTES / 1e6} MB.`);
  const lines = text.replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim() !== "");
  if (lines.length < 2) throw new Error("CSV needs a header row and at least one data row.");
  const header = splitLine(lines[0]).map((h) => h.toLowerCase());
  const iObs = header.indexOf("observation");
  if (iObs < 0) throw new Error('CSV must have an "observation" column.');
  const iCov = header.indexOf("covariate");
  const iState = header.indexOf("state");
  const rows = lines.slice(1);
  if (rows.length > MAX_UPLOAD_ROWS) throw new Error(`At most ${MAX_UPLOAD_ROWS} rows are supported (file has ${rows.length}).`);
  const obs: number[] = [];
  const cov: number[] = [];
  const states: number[] = [];
  rows.forEach((line, k) => {
    const cells = splitLine(line);
    const rowNo = k + 2;
    if (cells.length !== header.length) throw new Error(`Row ${rowNo}: expected ${header.length} values, found ${cells.length}.`);
    const o = cells[iObs];
    if (o !== "0" && o !== "1") throw new Error(`Row ${rowNo}: observation must be 0 or 1 (found "${o}").`);
    obs.push(Number(o));
    if (iCov >= 0) {
      const v = cells[iCov];
      const x = v === "" ? NaN : Number(v);
      if (!Number.isFinite(x)) throw new Error(`Row ${rowNo}: covariate must be a finite number (found "${v}").`);
      cov.push(x);
    }
    if (iState >= 0) {
      const s = cells[iState];
      if (s !== "0" && s !== "1") throw new Error(`Row ${rowNo}: state must be 0 or 1 (found "${s}").`);
      states.push(Number(s));
    }
  });
  const warnings: string[] = [];
  if (iCov >= 0) warnings.push("The covariate in the last row has no outgoing transition and is not used.");
  return { obs, covariate: iCov >= 0 ? cov : null, states: iState >= 0 ? states : null, warnings };
}
