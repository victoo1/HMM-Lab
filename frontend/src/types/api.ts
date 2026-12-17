// Response types mirror backend/main.py. In log arrays `null` means log 0 = -infinity.
export type Num = number | null;

export interface TwoStateParams {
  p_init1: number;
  switch01: number;
  switch10: number;
  emit1_s0: number;
  emit1_s1: number;
}

export interface SimulateResponse {
  states: number[];
  obs: number[];
  T: number;
  seed: number;
  params: TwoStateParams;
}

export interface InferenceResponse {
  T: number;
  K: number;
  log_pi: Num[];
  log_A: Num[][][];
  log_emit: Num[][];
  loglik: Num;
  possible: boolean;
  forward: { log_alpha: Num[][]; candidates: Num[][][]; log_norm: Num[]; filtered: Num[][]; filtered_defined: boolean[] };
  backward: { log_beta: Num[][]; terms: Num[][][]; loglik: Num };
  smoothing: { smoothed: Num[][]; log_joint: Num[][]; defined: boolean };
  viterbi: { log_delta: Num[][]; candidates: Num[][][]; pointers: number[][]; best_score: Num; path: number[] | null };
}

export interface StabilityResponse {
  T: number;
  obs: number[];
  log_prefix: Num[];
  naive_prefix: number[];
  naive_log_prefix: Num[];
  first_subnormal_t: number | null;
  first_underflow_t: number | null;
  first_impossible_t: number | null;
  agree_until_t: number;
  min_subnormal_log: number;
  tiny_log: number;
  lse_example: {
    values: Num[];
    max: Num;
    naive_terms: Num[];
    naive_sum: Num;
    naive_result: Num;
    shifted_terms: Num[];
    shifted_sum: Num;
    stable_result: Num;
  };
}

export interface HMMParams {
  pi: number[];
  A: number[][];
  B: number[][];
}

export interface EMStart {
  start: number;
  status: "converged" | "max_iter" | "failed";
  loglik: Num[];
  params: HMMParams[];
  decreases: [number, number][];
  retained_rows: [number, string, number][];
  message: string;
}

export interface EMResponse {
  status: string;
  best_start: number | null;
  starts: EMStart[];
  runtime_s: number;
  decoded?: number[] | null;
  smoothed?: Num[][];
  alignment?: {
    perm: number[];
    cost: string;
    aligned_params: HMMParams;
    aligned_history: HMMParams[];
    aligned_decoded: number[] | null;
    aligned_smoothed: Num[][] | null;
  };
}

export interface CovStart {
  start: number[];
  theta: number[] | null;
  nll: Num;
  converged: boolean;
  message: string;
  n_iter: number;
  n_evals: number;
  iterates: number[][];
  objective: Num[];
  boundary: boolean;
  error: string | null;
}

export interface CovariateResponse {
  simulated: boolean;
  T: number;
  separation: "low" | "high";
  seed: number | null;
  x: number[];
  obs: number[];
  true_states: number[] | null;
  truth: Record<string, number> | null;
  emission_y1: [number, number];
  pi: number[];
  names: string[];
  bounds: [number, number];
  fit: {
    status: "converged" | "failed";
    theta: number[] | null;
    loglik: Num;
    best_start: number | null;
    boundary: boolean;
    boundary_params: string[];
    runtime_s: number;
    starts: CovStart[];
  };
}

export interface SliceResponse {
  pair: [number, number];
  names: [string, string];
  grid_i: number[];
  grid_j: number[];
  loglik: Num[][];
  fixed: number[];
  n: number;
  runtime_s: number;
  label: string;
}

export interface CoefSummary {
  truth: number;
  mean: Num;
  median: Num;
  sd: Num;
  bias: Num;
  rmse: Num;
}

export interface ScenarioSummary {
  id: string;
  T: number;
  separation: string;
  attempted: number;
  succeeded: number;
  failed: number;
  failure_rate: Num;
  boundary_hits: number;
  boundary_rate_among_successes: Num;
  coefficients: Record<string, CoefSummary>;
  runtime_s: { mean: number; max: number; total: number } | null;
}

export interface StudyRecord {
  scenario: string;
  T: number;
  separation: string;
  replicate: number;
  status: string;
  theta: number[] | null;
  loglik: Num;
  loglik_truth: Num;
  boundary: boolean;
  boundary_params: string[];
  runtime_s: number;
  error: string | null;
}

export interface StudyResponse {
  full: {
    name: string;
    summary: { n_records: number; scenarios: Record<string, ScenarioSummary> };
    metadata: Record<string, unknown> & { runs: { wall_clock_s?: number; workers: number; reps_per_scenario: number; started_utc: string }[] };
    records: StudyRecord[];
  } | null;
  pilot_summary: { n_records: number } | null;
  truth: Record<string, number>;
}

export interface ApplicationResponse {
  dates: string[];
  prcp_mm: number[];
  obs: number[];
  threshold_mm: number;
  n_days: number;
  wet_fraction: number;
  fit: {
    status: string;
    best_start: number;
    loglik: number;
    iterations: number;
    message: string;
    starts: { status: string; final_loglik: Num; iterations: number; loglik: Num[]; decreases: [number, number][] }[];
    settings: { K: number; n_starts: number; max_iter: number; tol: number; seed: number };
  };
  params: HMMParams;
  state_order: string;
  expected_duration_days: Num[];
  smoothed: number[][];
  viterbi: number[] | null;
  filtered: number[][];
  provenance: Record<string, unknown> & { station: string; station_name: string; url: string; retrieved: string; citation: string; license: string; date_range: string[]; n_trace_days: number; raw_sha256: string };
  precomputed: boolean;
}
