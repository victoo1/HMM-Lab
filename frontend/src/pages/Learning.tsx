import { useEffect, useMemo, useState } from "react";
import { api } from "../api/endpoints";
import { useRun } from "../api/useRun";
import { Plot, type PlotData, type PlotLayout } from "../components/Plot";
import { Tex } from "../components/Tex";
import { Button, Callout, Card, ErrorPanel, Loading, NumberField, PageHeader, Segmented, Select, StaleNotice, Stat, StateTag, Table } from "../components/ui";
import { NEUTRAL, STATE_COLOR, STATE_SYMBOL, TRUTH_COLOR } from "../lib/colors";
import { fmtLog, fmtNum, range } from "../lib/format";
import type { CovariateResponse, EMResponse, HMMParams, SimulateResponse, SliceResponse, TwoStateParams } from "../types/api";

// Each covariate fit response gets its own id. The slice card is keyed by it, so a new
// fit (new seed, T or separation, or even a repeat) discards the previous slice and
// aborts any slice request still pending for the previous fit.
const fitIds = new WeakMap<CovariateResponse, number>();
let nextFitId = 0;
function fitId(r: CovariateResponse): number {
  let id = fitIds.get(r);
  if (id === undefined) {
    id = ++nextFitId;
    fitIds.set(r, id);
  }
  return id;
}

const START_COLORS = ["#14213d", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647", "#257de0", "#f47230", "#8a93a6"];

export default function Learning() {
  const [mode, setMode] = useState<"em" | "cov">("em");
  return (
    <div>
      <PageHeader eyebrow="Lab 3" title="Learning & Optimization">
        Estimate unknown parameters from observations alone. Baum–Welch EM fits a homogeneous HMM from expected counts; the covariate model estimates
        logistic transition coefficients by maximizing the Forward likelihood with L-BFGS-B. Truth is used only after fitting, to evaluate the estimates.
      </PageHeader>
      <div className="mb-5">
        <Segmented label="Method" value={mode} onChange={setMode} options={[{ value: "em", label: "Baum–Welch EM" }, { value: "cov", label: "Covariate HMM" }]} />
      </div>
      {/* Both stay mounted so switching tabs keeps each result. */}
      <div hidden={mode !== "em"}>
        <EMSection />
      </div>
      <div hidden={mode !== "cov"}>
        <CovariateSection />
      </div>
    </div>
  );
}

// ======================================================================== EM

interface EMInputs {
  truth: TwoStateParams;
  T: number;
  simSeed: number;
  n_starts: number;
  max_iter: number;
  tol: number;
  emSeed: number;
  learn_pi: boolean;
}

function toHMM(p: TwoStateParams): HMMParams {
  return {
    pi: [1 - p.p_init1, p.p_init1],
    A: [
      [1 - p.switch01, p.switch01],
      [p.switch10, 1 - p.switch10],
    ],
    B: [
      [1 - p.emit1_s0, p.emit1_s0],
      [1 - p.emit1_s1, p.emit1_s1],
    ],
  };
}

async function runEM(i: EMInputs, requestId: string, signal: AbortSignal): Promise<{ sim: SimulateResponse; fit: EMResponse }> {
  const sim = await api.simulate({ params: i.truth, T: i.T, seed: i.simSeed }, { requestId: `${requestId}-sim`, signal });
  const fit = await api.em(
    { obs: sim.obs, K: 2, M: 2, n_starts: i.n_starts, max_iter: i.max_iter, tol: i.tol, seed: i.emSeed, learn_pi: i.learn_pi, truth: toHMM(i.truth) },
    { requestId, signal },
  );
  return { sim, fit };
}

function EMSection() {
  const [inp, setInp] = useState<EMInputs>({
    truth: { p_init1: 0.5, switch01: 0.05, switch10: 0.1, emit1_s0: 0.15, emit1_s1: 0.85 },
    T: 500,
    simSeed: 615,
    n_starts: 3,
    max_iter: 200,
    tol: 1e-6,
    emSeed: 0,
    learn_pi: true,
  });
  const run = useRun(runEM);
  const r = run.result;
  const valid =
    Object.values(inp.truth).every((v) => v >= 0 && v <= 1) &&
    Number.isInteger(inp.T) && inp.T >= 2 && inp.T <= 5000 &&
    Number.isInteger(inp.n_starts) && inp.n_starts >= 1 && inp.n_starts <= 10 &&
    Number.isInteger(inp.max_iter) && inp.max_iter >= 1 && inp.max_iter <= 1000 &&
    inp.tol > 0 && Number.isInteger(inp.simSeed) && Number.isInteger(inp.emSeed);
  const stale = r !== null && JSON.stringify(run.resultInputs) !== JSON.stringify(inp);
  const set = (k: keyof TwoStateParams) => (v: number) => setInp({ ...inp, truth: { ...inp.truth, [k]: v } });

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
      <div className="flex flex-col gap-4">
        <Card title="Simulated truth" subtitle="Used to generate data, then only to evaluate the fit.">
          <div className="grid grid-cols-2 gap-3">
            <NumberField label="P(S₁=1)" value={inp.truth.p_init1} min={0} max={1} onChange={set("p_init1")} />
            <NumberField label="P(0→1)" value={inp.truth.switch01} min={0} max={1} onChange={set("switch01")} />
            <NumberField label="P(1→0)" value={inp.truth.switch10} min={0} max={1} onChange={set("switch10")} />
            <NumberField label="P(Y=1|S=0)" value={inp.truth.emit1_s0} min={0} max={1} onChange={set("emit1_s0")} />
            <NumberField label="P(Y=1|S=1)" value={inp.truth.emit1_s1} min={0} max={1} onChange={set("emit1_s1")} />
            <NumberField label="Length T" value={inp.T} min={2} max={5000} step={1} integer onChange={(v) => setInp({ ...inp, T: v })} />
            <NumberField label="Data seed" value={inp.simSeed} min={0} max={4294967295} step={1} integer onChange={(v) => setInp({ ...inp, simSeed: v })} />
          </div>
        </Card>
        <Card title="EM settings">
          <div className="grid grid-cols-2 gap-3">
            <NumberField label="Starts" value={inp.n_starts} min={1} max={10} step={1} integer onChange={(v) => setInp({ ...inp, n_starts: v })} hint="Deterministic random starts: start s uses SeedSequence(seed, spawn_key=(s,)). Each start is strictly positive." />
            <NumberField label="Max iterations" value={inp.max_iter} min={1} max={1000} step={1} integer onChange={(v) => setInp({ ...inp, max_iter: v })} />
            <NumberField label="Tolerance" value={inp.tol} min={1e-12} max={1} step={1e-6} onChange={(v) => setInp({ ...inp, tol: v })} hint="Stop when the log-likelihood increase is below this value." />
            <NumberField label="Start seed" value={inp.emSeed} min={0} max={4294967295} step={1} integer onChange={(v) => setInp({ ...inp, emSeed: v })} />
          </div>
          <label className="mt-3 flex items-center gap-2 text-sm">
            <input type="checkbox" checked={inp.learn_pi} onChange={(e) => setInp({ ...inp, learn_pi: e.target.checked })} />
            Learn the initial distribution π
          </label>
          {!inp.learn_pi && <p className="mt-1 text-xs text-muted">π is fixed at (0.5, 0.5).</p>}
          <div className="mt-4">
            <Button onClick={() => void run.run(inp)} disabled={!valid} busy={run.loading}>
              Simulate &amp; fit with EM
            </Button>
          </div>
        </Card>
        <Card title="Updates from expected counts">
          <Tex block>{"\\hat A_{ij} = \\frac{\\sum_{t<T}\\xi_t(i,j)}{\\sum_{t<T}\\gamma_t(i)},\\qquad \\hat B_{jm} = \\frac{\\sum_{t:y_t=m}\\gamma_t(j)}{\\sum_t \\gamma_t(j)}"}</Tex>
          <p className="text-xs leading-relaxed text-muted">
            γ and ξ come from Forward–Backward under the current parameters. A row whose expected count is zero keeps its previous value. Likelihood decreases larger
            than 10⁻⁸ are reported, never clipped.
          </p>
        </Card>
      </div>
      <div className="flex min-w-0 flex-col gap-4">
        {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
        {!r && !run.loading && !run.error && <Callout title="Ready">Press <strong>Simulate &amp; fit with EM</strong> to generate data from the truth on the left and fit it.</Callout>}
        {!r && run.loading && <Loading label="Simulating and fitting…" />}
        {r && run.resultInputs && (
          <>
            <StaleNotice show={stale} />
            {run.loading && <Loading label="Fitting; showing the previous result." />}
            <EMResults sim={r.sim} fit={r.fit} inputs={run.resultInputs} />
          </>
        )}
      </div>
    </div>
  );
}

function Heatmap({ title, matrix, truth, rowLabel, colLabel }: { title: string; matrix: number[][]; truth: number[][] | null; rowLabel: string; colLabel: string }) {
  const data = useMemo<PlotData[]>(
    () => [
      {
        type: "heatmap",
        z: matrix,
        x: matrix[0].map((_, j) => `${colLabel}=${j}`),
        y: matrix.map((_, i) => `${rowLabel}=${i}`),
        zmin: 0,
        zmax: 1,
        colorscale: [
          [0, "#f4f8fd"],
          [1, "#1d4e89"],
        ],
        showscale: false,
        hovertemplate: "%{y}, %{x}: %{z:.4f}<extra></extra>",
      } as PlotData,
    ],
    [matrix, rowLabel, colLabel],
  );
  const layout = useMemo<Partial<PlotLayout>>(
    () => ({
      margin: { t: 8, r: 8, b: 36, l: 56 },
      yaxis: { autorange: "reversed" },
      annotations: matrix.flatMap((row, i) =>
        row.map((v, j) => ({
          x: `${colLabel}=${j}`,
          y: `${rowLabel}=${i}`,
          text: `${v.toFixed(3)}${truth ? `<br><span style="font-size:10px">true ${truth[i][j].toFixed(2)}</span>` : ""}`,
          showarrow: false,
          font: { color: v > 0.55 ? "#ffffff" : "#14213d", family: "JetBrains Mono, monospace", size: 12 },
        })),
      ),
    }),
    [matrix, truth, rowLabel, colLabel],
  );
  return (
    <div>
      <p className="mb-1 text-sm font-semibold text-navy">{title}</p>
      <Plot data={data} layout={layout} height={190} ariaLabel={`${title} heatmap`} />
    </div>
  );
}

function EMResults({ sim, fit, inputs }: { sim: SimulateResponse; fit: EMResponse; inputs: EMInputs }) {
  const best = fit.best_start !== null ? fit.starts[fit.best_start] : null;
  const al = fit.alignment;
  const nIter = best ? best.params.length : 0;
  const [iter, setIter] = useState(nIter - 1);
  useEffect(() => setIter(nIter - 1), [nIter, fit]);
  const truth = toHMM(inputs.truth);
  const shown = al ? al.aligned_history[Math.min(iter, nIter - 1)] : best?.params[Math.min(iter, nIter - 1)];

  const llData = useMemo<PlotData[]>(
    () =>
      fit.starts.map((s, k) => ({
        x: range(s.loglik.length, 0),
        y: s.loglik,
        name: `start ${s.start}${k === fit.best_start ? " (best)" : ""} · ${s.status}`,
        mode: "lines",
        line: { color: START_COLORS[k % START_COLORS.length], width: k === fit.best_start ? 3 : 1.5, dash: k === fit.best_start ? "solid" : "dot" },
      })),
    [fit],
  );
  const llLayout = useMemo<Partial<PlotLayout>>(
    () => ({
      xaxis: { title: { text: "EM iteration k" } },
      yaxis: { title: { text: "observed-data log likelihood ℓ(θₖ)" } },
      shapes: [{ type: "line", x0: iter, x1: iter, yref: "paper", y0: 0, y1: 1, line: { color: "#8a93a6", width: 1, dash: "dot" } }],
    }),
    [iter],
  );

  const ts = range(sim.T);
  const decodedData = useMemo<PlotData[]>(() => {
    if (!al || !al.aligned_smoothed) return [];
    return [
      { x: ts, y: al.aligned_smoothed.map((r) => r[1]), name: "smoothed P(Sₜ=1 | y), estimated model", mode: "lines", line: { color: STATE_COLOR[1], width: 1.5 } },
      { x: ts, y: (al.aligned_decoded ?? []).map((s) => (s === 1 ? 1.08 : -0.08)), name: "Viterbi decoded state (1 high, 0 low)", mode: "markers", marker: { symbol: (al.aligned_decoded ?? []).map((s) => STATE_SYMBOL[s]), color: (al.aligned_decoded ?? []).map((s) => STATE_COLOR[s]), size: 5 } },
      { x: ts, y: sim.states.map((s) => (s === 1 ? 1.16 : -0.16)), name: "simulated truth (1 high, 0 low)", mode: "markers", marker: { symbol: "line-ns-open", color: TRUTH_COLOR, size: 6 } },
    ] as PlotData[];
  }, [al, sim, ts]);
  const decLayout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: "time t" } }, yaxis: { range: [-0.25, 1.25], title: { text: "probability / state" } }, legend: { orientation: "h", y: -0.3 } }), []);

  const agreement = al?.aligned_decoded ? al.aligned_decoded.filter((s, i) => s === sim.states[i]).length / sim.T : null;
  const est = al?.aligned_params;

  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Status (best start)" value={fit.status} />
        <Stat label="Final log likelihood" value={best ? fmtLog(best.loglik[best.loglik.length - 1], 3) : "—"} />
        <Stat label="Iterations" value={best ? best.loglik.length - 1 : "—"} />
        <Stat label="Runtime" value={`${fit.runtime_s.toFixed(2)} s`} note={`${fit.starts.length} starts, T = ${sim.T}`} />
      </div>
      {fit.starts.some((s) => s.decreases.length > 0) && (
        <Callout tone="warn" title="Likelihood decreased beyond tolerance">
          {fit.starts.filter((s) => s.decreases.length).map((s) => `start ${s.start}: ${s.decreases.length} decrease(s)`).join("; ")}
        </Callout>
      )}
      {fit.status === "failed" && <Callout tone="error" title="All starts failed">{fit.starts.map((s) => s.message).join("; ")}</Callout>}
      <Card title="Log likelihood per EM iteration" subtitle="EM never decreases the observed-data likelihood; starts can converge to different local maxima.">
        <Plot data={llData} layout={llLayout} height={300} ariaLabel="Log likelihood by EM iteration for each start" />
        <Table
          className="mt-3"
          head={["start", "status", "iterations", "final ℓ", "decreases", "rows kept (zero counts)"]}
          rows={fit.starts.map((s) => [
            s.start + (s.start === fit.best_start ? " ★" : ""),
            s.status,
            s.loglik.length - 1,
            fmtLog(s.loglik[s.loglik.length - 1], 4),
            s.decreases.length,
            s.retained_rows.length,
          ])}
        />
      </Card>
      {shown && (
        <Card
          title="Parameter estimates by iteration"
          subtitle={al ? `Best start, relabelled to match the truth (permutation [${al.perm.join(", ")}], chosen after fitting by minimizing the squared distance of A and B).` : "Best start."}
        >
          <label className="mb-3 flex items-center gap-3 text-sm">
            Iteration
            <input type="range" min={0} max={nIter - 1} value={iter} onChange={(e) => setIter(Number(e.target.value))} className="w-72" aria-label="EM iteration" />
            <span className="font-mono">
              k = {iter} · ℓ = {best ? fmtLog(best.loglik[iter], 3) : ""}
            </span>
          </label>
          <div className="grid gap-4 md:grid-cols-2">
            <Heatmap title="Transition matrix A (row = from)" matrix={shown.A} truth={truth.A} rowLabel="from" colLabel="to" />
            <Heatmap title="Emission matrix B (row = state)" matrix={shown.B} truth={truth.B} rowLabel="S" colLabel="Y" />
          </div>
        </Card>
      )}
      {est && (
        <Card title="Estimated vs true parameters" subtitle="Final estimates of the best start after label alignment.">
          <Table
            head={["parameter", "true", "estimate", "difference"]}
            rows={[
              ["π₁ = P(S₁=1)", truth.pi[1], est.pi[1]],
              ["A[0,1] = P(0→1)", truth.A[0][1], est.A[0][1]],
              ["A[1,0] = P(1→0)", truth.A[1][0], est.A[1][0]],
              ["B[0,1] = P(Y=1|S=0)", truth.B[0][1], est.B[0][1]],
              ["B[1,1] = P(Y=1|S=1)", truth.B[1][1], est.B[1][1]],
            ].map(([n, t, e]) => [n as string, fmtNum(t as number, 3), fmtNum(e as number, 4), fmtNum((e as number) - (t as number), 4)])}
          />
          <p className="mt-2 text-xs text-muted">
            With one sequence, π₁ is estimated from a single time point, so its estimate is often near 0 or 1. Agreement of the decoded path with the simulated truth:{" "}
            <strong>{agreement === null ? "—" : `${(agreement * 100).toFixed(1)}%`}</strong>.
          </p>
        </Card>
      )}
      {decodedData.length > 0 && (
        <Card title="Decoded states vs simulated truth" subtitle="Inference uses the estimated parameters; the truth row is shown only for comparison.">
          <div className="mb-2 flex gap-4 text-sm"><StateTag k={0} /><StateTag k={1} /></div>
          <Plot data={decodedData} layout={decLayout} height={300} ariaLabel="Decoded states, smoothed probability and simulated truth" />
        </Card>
      )}
    </>
  );
}

// ================================================================= covariate

interface CovInputs {
  T: 100 | 500;
  separation: "low" | "high";
  seed: number;
}

const logistic = (z: number) => 1 / (1 + Math.exp(-z));
const PAIRS: [number, number][] = [[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]];

function CovariateSection() {
  const [inp, setInp] = useState<CovInputs>({ T: 500, separation: "high", seed: 615 });
  const run = useRun((i: CovInputs, requestId: string, signal: AbortSignal) => api.covariate(i, { requestId, signal }));
  const r = run.result;
  const stale = r !== null && JSON.stringify(run.resultInputs) !== JSON.stringify(inp);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
      <div className="flex flex-col gap-4">
        <Card title="Simulation" subtitle="Covariates x_t ~ N(0,1); π and emissions are known and fixed.">
          <div className="flex flex-col gap-3">
            <Select label="Sequence length T" value={inp.T} options={[{ value: 100, label: "100" }, { value: 500, label: "500" }]} onChange={(v) => setInp({ ...inp, T: v })} />
            <Select
              label="Emission separation"
              value={inp.separation}
              options={[{ value: "high", label: "High: P(Y=1|S) = (0.15, 0.85)" }, { value: "low", label: "Low: P(Y=1|S) = (0.35, 0.65)" }]}
              onChange={(v) => setInp({ ...inp, separation: v })}
            />
            <NumberField label="Seed" value={inp.seed} min={0} max={4294967295} step={1} integer onChange={(v) => setInp({ ...inp, seed: v })} />
            <div>
              <Button onClick={() => void run.run(inp)} disabled={!Number.isInteger(inp.seed) || inp.seed < 0} busy={run.loading}>
                Simulate &amp; fit
              </Button>
            </div>
          </div>
        </Card>
        <Card title="Model">
          <Tex block>{"q_{01,t} = \\operatorname{logit}^{-1}(\\alpha_{01} + \\beta_{01} x_t)"}</Tex>
          <Tex block>{"q_{10,t} = \\operatorname{logit}^{-1}(\\alpha_{10} + \\beta_{10} x_t)"}</Tex>
          <Tex block>{"A_t = \\begin{pmatrix}1-q_{01,t} & q_{01,t}\\\\ q_{10,t} & 1-q_{10,t}\\end{pmatrix}"}</Tex>
          <p className="text-xs leading-relaxed text-muted">
            True θ = (α₀₁, β₀₁, α₁₀, β₁₀) = (−1, 0.8, −0.8, −0.6). The optimizer minimizes the negative Forward log likelihood with an exact gradient from Forward–Backward, using
            L-BFGS-B with bounds [−8, 8] and starts (0,0,0,0), (−1,0,−1,0), (−1,−0.5,−1,0.5). The best converged start is reported; estimates within 10⁻⁴ of a bound are flagged.
          </p>
        </Card>
      </div>
      <div className="flex min-w-0 flex-col gap-4">
        {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
        {!r && !run.loading && !run.error && <Callout title="Ready">Press <strong>Simulate &amp; fit</strong>.</Callout>}
        {!r && run.loading && <Loading label="Simulating and fitting with three starts…" />}
        {r && (
          <>
            <StaleNotice show={stale} />
            {run.loading && <Loading label="Fitting; showing the previous result." />}
            <CovResults r={r} />
          </>
        )}
      </div>
    </div>
  );
}

function CovResults({ r }: { r: CovariateResponse }) {
  const f = r.fit;
  const truth = r.truth ? r.names.map((n) => r.truth![n]) : null;
  const xs = useMemo(() => Array.from({ length: 121 }, (_, i) => -3 + i * 0.05), []);
  const curveData = useMemo<PlotData[]>(() => {
    const d: PlotData[] = [];
    const add = (th: number[], label: string, dash: "dash" | "solid", width: number) => {
      d.push({ x: xs, y: xs.map((x) => logistic(th[0] + th[1] * x)), name: `${label} P(0→1 | x)`, mode: "lines", line: { color: STATE_COLOR[0], dash, width } });
      d.push({ x: xs, y: xs.map((x) => logistic(th[2] + th[3] * x)), name: `${label} P(1→0 | x)`, mode: "lines", line: { color: STATE_COLOR[1], dash, width } });
    };
    if (truth) add(truth, "true", "dash", 2);
    if (f.theta) add(f.theta, "fitted", "solid", 3);
    return d;
  }, [xs, truth, f.theta]);
  const curveLayout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: "covariate x" } }, yaxis: { title: { text: "switching probability" }, range: [0, 1] }, hovermode: "closest" }), []);

  const objData = useMemo<PlotData[]>(
    () =>
      f.starts.map((s, k) => ({
        x: range(s.objective.length, 0),
        y: s.objective,
        name: `start ${k} (${s.start.join(", ")})${k === f.best_start ? " best" : ""}`,
        mode: "lines+markers",
        marker: { size: 5 },
        line: { color: START_COLORS[k], width: k === f.best_start ? 3 : 1.5 },
      })),
    [f],
  );
  const objLayout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: "accepted L-BFGS-B iteration" } }, yaxis: { title: { text: "negative log likelihood" } } }), []);

  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Optimizer status" value={f.status} note={f.best_start !== null ? `best start ${f.best_start}` : undefined} />
        <Stat label="Log likelihood" value={fmtLog(f.loglik, 3)} />
        <Stat label="Runtime" value={`${f.runtime_s.toFixed(2)} s`} note="3 starts" />
        <Stat label="Boundary" value={f.boundary ? "hit" : "none"} note={f.boundary_params.join(", ") || undefined} />
      </div>
      {f.status === "failed" && <Callout tone="error" title="No start converged to a finite solution">{f.starts.map((s) => s.message).join("; ")}</Callout>}
      {f.boundary && (
        <Callout tone="warn" title="Estimate on the optimization boundary">
          {f.boundary_params.join(", ")} reached ±8. With short or weakly informative sequences the likelihood can keep increasing as a slope grows, so the bound, not the
          data, determines the value. This is reported, not hidden.
        </Callout>
      )}
      <Card title="Switching probability curves" subtitle="True (dashed) versus fitted (solid) transition probabilities as functions of the covariate.">
        <div className="mb-2 flex gap-4 text-sm">
          <span>
            <span style={{ color: STATE_COLOR[0] }}>━</span> leaving state 0
          </span>
          <span>
            <span style={{ color: STATE_COLOR[1] }}>━</span> leaving state 1
          </span>
        </div>
        <Plot data={curveData} layout={curveLayout} height={320} ariaLabel="True and fitted switching probability curves" />
      </Card>
      <Card title="Coefficients">
        <Table
          head={["coefficient", "true", "fitted", ...f.starts.map((_, k) => `start ${k}`)]}
          rows={r.names.map((n, j) => [
            n,
            truth ? fmtNum(truth[j], 2) : "—",
            f.theta ? fmtNum(f.theta[j], 4) + (f.boundary_params.includes(n) ? " (bound)" : "") : "—",
            ...f.starts.map((s) => (s.theta ? fmtNum(s.theta[j], 4) : "—")),
          ])}
        />
        <Table
          className="mt-3"
          head={["start", "initial θ", "converged", "iterations", "evaluations", "final −ℓ", "message"]}
          rows={f.starts.map((s, k) => [k + (k === f.best_start ? " ★" : ""), `(${s.start.join(", ")})`, s.converged ? "yes" : "no", s.n_iter, s.n_evals, fmtNum(s.nll, 4), <span className="font-sans text-xs">{s.message}</span>])}
        />
      </Card>
      <Card title="Optimization traces" subtitle="Objective at every accepted iterate, recorded by the optimizer callback (not reconstructed).">
        <Plot data={objData} layout={objLayout} height={280} ariaLabel="Objective value by accepted iteration for each start" />
      </Card>
      {f.theta && <SliceCard key={fitId(r)} r={r} />}
    </>
  );
}

function SliceCard({ r }: { r: CovariateResponse }) {
  const f = r.fit;
  const [pairIdx, setPairIdx] = useState(0);
  const [n, setN] = useState(15);
  const [span, setSpan] = useState(2);
  const run = useRun((body: { pair: [number, number]; n: number; span: number }, requestId: string, signal: AbortSignal) =>
    api.slice({ x: r.x, obs: r.obs, separation: r.separation, theta: f.theta!, ...body }, { requestId, signal }),
  );
  const inputs = { pair: PAIRS[pairIdx], n, span };
  const s = run.result;
  const stale = s !== null && JSON.stringify(run.resultInputs) !== JSON.stringify(inputs);
  const valid = Number.isInteger(n) && n >= 3 && n <= 31 && span > 0 && span <= 8;
  return (
    <Card title="Conditional log-likelihood slice" subtitle="Two coefficients vary over a grid; the other two stay fixed at their fitted values. This is not a profile likelihood.">
      <div className="mb-3 grid gap-3 sm:grid-cols-4">
        <Select label="Coefficient pair" value={pairIdx} options={PAIRS.map((p, k) => ({ value: k, label: `${r.names[p[0]]} × ${r.names[p[1]]}` }))} onChange={setPairIdx} />
        <NumberField label="Grid points per axis" value={n} min={3} max={31} step={1} integer onChange={setN} hint="Default 15 × 15; the server allows at most 31 × 31." />
        <NumberField label="Half-width" value={span} min={0.1} max={8} step={0.5} onChange={setSpan} hint="Grid spans fitted value ± half-width, clipped to [−8, 8]." />
        <div className="flex items-end">
          <Button onClick={() => void run.run(inputs)} disabled={!valid} busy={run.loading}>
            Compute slice
          </Button>
        </div>
      </div>
      {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
      {stale && <StaleNotice show>The slice below was computed for different settings.</StaleNotice>}
      {s && <SlicePlot s={s} r={r} />}
      {!s && !run.loading && <p className="text-sm text-muted">Computed only on request ({n} × {n} = {n * n} likelihood evaluations).</p>}
    </Card>
  );
}

function SlicePlot({ s, r }: { s: SliceResponse; r: CovariateResponse }) {
  const f = r.fit;
  const [i, j] = s.pair;
  const best = f.best_start !== null ? f.starts[f.best_start] : null;
  const data = useMemo<PlotData[]>(() => {
    const d: PlotData[] = [
      {
        type: "contour",
        x: s.grid_i,
        y: s.grid_j,
        z: s.loglik,
        colorscale: [
          [0, "#f4f8fd"],
          [1, "#1d4e89"],
        ],
        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#14213d" } },
        colorbar: { title: { text: "log lik." }, thickness: 12 },
        hovertemplate: `${s.names[0]}=%{x:.3f}<br>${s.names[1]}=%{y:.3f}<br>log lik.=%{z:.3f}<extra></extra>`,
        name: "conditional log likelihood",
      } as PlotData,
    ];
    if (best)
      d.push({
        x: best.iterates.map((t) => t[i]),
        y: best.iterates.map((t) => t[j]),
        mode: "lines+markers",
        name: "best start's iterates (projected)",
        line: { color: "#f47230", width: 1.5 },
        marker: { size: 6, color: "#f47230" },
      });
    d.push({ x: [s.fixed[i]], y: [s.fixed[j]], mode: "markers", name: "fitted θ", marker: { symbol: "star", size: 14, color: "#14213d" } });
    if (r.truth) d.push({ x: [r.truth[s.names[0]]], y: [r.truth[s.names[1]]], mode: "markers", name: "true θ", marker: { symbol: "x", size: 12, color: NEUTRAL, line: { width: 2, color: NEUTRAL } } });
    return d;
  }, [s, best, r.truth, i, j]);
  const layout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: s.names[0] } }, yaxis: { title: { text: s.names[1] } }, hovermode: "closest", legend: { orientation: "h", y: -0.2 } }), [s]);
  return (
    <>
      <Plot data={data} layout={layout} height={440} ariaLabel={`Conditional log-likelihood slice over ${s.names.join(" and ")}`} />
      <p className="mt-2 text-xs leading-relaxed text-muted">
        {s.n} × {s.n} grid computed in {s.runtime_s.toFixed(2)} s. Orange points are the optimizer's iterates projected onto this pair; the other two coefficients also changed
        along the way, so their actual objective values differ from the slice surface beneath them.
      </p>
    </>
  );
}
