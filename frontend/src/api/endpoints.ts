import { apiFetch } from "./client";
import type {
  ApplicationResponse,
  CovariateResponse,
  EMResponse,
  InferenceResponse,
  SimulateResponse,
  SliceResponse,
  StabilityResponse,
  StudyResponse,
  TwoStateParams,
  HMMParams,
} from "../types/api";

type Opt = { requestId?: string; signal?: AbortSignal };

export const api = {
  health: (o: Opt = {}) => apiFetch<{ status: string; frontend_built: boolean }>("/api/health", o),
  simulate: (body: { params: TwoStateParams; T: number; seed: number }, o: Opt = {}) =>
    apiFetch<SimulateResponse>("/api/simulate", { ...o, body }),
  inference: (body: { params: TwoStateParams; obs: number[]; covariate?: { x: number[]; theta: number[] } }, o: Opt = {}) =>
    apiFetch<InferenceResponse>("/api/inference", { ...o, body }),
  stability: (body: { params: TwoStateParams; T?: number; seed?: number; obs?: number[] }, o: Opt = {}) =>
    apiFetch<StabilityResponse>("/api/stability", { ...o, body }),
  em: (
    body: { obs: number[]; K: number; M?: number; n_starts: number; max_iter: number; tol: number; seed: number; learn_pi: boolean; truth?: HMMParams },
    o: Opt = {},
  ) => apiFetch<EMResponse>("/api/em/fit", { ...o, body }),
  covariate: (body: { T: 100 | 500; separation: "low" | "high"; seed: number }, o: Opt = {}) =>
    apiFetch<CovariateResponse>("/api/covariate/fit", { ...o, body }),
  slice: (
    body: { x: number[]; obs: number[]; separation: string; theta: number[]; pair: [number, number]; n: number; span: number },
    o: Opt = {},
  ) => apiFetch<SliceResponse>("/api/optimization/slice", { ...o, body }),
  study: (o: Opt = {}) => apiFetch<StudyResponse>("/api/study", o),
  weather: (o: Opt = {}) => apiFetch<ApplicationResponse>("/api/applications/weather", o),
  weatherFit: (
    body: { K: number; n_starts: number; max_iter: number; tol: number; seed: number; threshold_mm: number; start?: string; end?: string },
    o: Opt = {},
  ) => apiFetch<ApplicationResponse>("/api/applications/weather/fit", { ...o, body }),
};
