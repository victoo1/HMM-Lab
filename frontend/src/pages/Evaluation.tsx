import { useEffect, useMemo, useState } from "react";
import { api } from "../api/endpoints";
import { useRun } from "../api/useRun";
import { Plot, type PlotData, type PlotLayout } from "../components/Plot";
import { Tex } from "../components/Tex";
import { Callout, Card, ErrorPanel, Loading, PageHeader, Segmented, Stat, Table } from "../components/ui";
import { fmtNum, pct } from "../lib/format";
import type { ScenarioSummary, StudyRecord, StudyResponse } from "../types/api";

const NAMES = ["alpha01", "beta01", "alpha10", "beta10"];
const PRETTY: Record<string, string> = { alpha01: "α₀₁", beta01: "β₀₁", alpha10: "α₁₀", beta10: "β₁₀" };
const SC_LABEL: Record<string, string> = { T100_low: "T=100, low", T100_high: "T=100, high", T500_low: "T=500, low", T500_high: "T=500, high" };
const ORDER = ["T100_low", "T100_high", "T500_low", "T500_high"];

export default function Evaluation() {
  const run = useRun((_: null, requestId: string, signal: AbortSignal) => api.study({ requestId, signal }));
  useEffect(() => {
    void run.run(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const d = run.result;
  return (
    <div>
      <PageHeader eyebrow="Lab 4" title="Statistical Evaluation">
        How well does the covariate HMM fitter from Lab 3 recover the true coefficients? A 2 × 2 Monte Carlo study varies sequence length and emission separation
        while holding the truth and optimizer settings fixed. Results were computed offline and are read from committed files.
      </PageHeader>
      {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
      {run.loading && !d && <Loading label="Loading study results…" />}
      {d && d.full && <Study d={d} />}
      {d && !d.full && <Callout tone="warn">No full-study results were found on the server.</Callout>}
    </div>
  );
}

function Study({ d }: { d: StudyResponse }) {
  const full = d.full!;
  const sum = full.summary.scenarios;
  const meta = full.metadata;
  const lastRun = meta.runs.find((r) => r.reps_per_scenario !== undefined && (r as { to_run?: number }).to_run! > 0) ?? meta.runs[0];
  const total = full.summary.n_records;
  const truth = d.truth;
  const [include, setInclude] = useState<"all" | "interior">("all");

  const recs = full.records;
  const ok = recs.filter((r) => r.status === "converged");

  return (
    <div className="flex flex-col gap-5">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Fits in the committed study" value={`${total}`} note={`${total} attempted fits`} />
        <Stat label="Converged" value={`${ok.length} / ${total}`} />
        <Stat label="Master seed" value={String(meta.master_seed)} note="SeedSequence(615, spawn_key=(scenario, replicate))" />
        <Stat label="Wall-clock time" value={lastRun?.wall_clock_s ? `${lastRun.wall_clock_s.toFixed(1)} s` : "—"} note={lastRun ? `${lastRun.workers} worker processes` : undefined} />
      </div>
      <Callout tone="info" title="Provenance">
        Full study: {Object.values(sum).map((s) => s.attempted).join(" + ")} = {total} attempted fits (100 replicates per scenario), run with{" "}
        <code>python experiments/run_monte_carlo.py --reps 100 --workers 8 --out data/monte_carlo/full</code> on {lastRun?.started_utc?.slice(0, 10)} (UTC) and summarized
        with <code>python experiments/summarize.py data/monte_carlo/full</code>.
        {d.pilot_summary && ` A separate ${d.pilot_summary.n_records}-fit pilot (10 per scenario, same seeds as the first 10 replicates) is kept in data/monte_carlo/pilot and is not mixed into these results.`}{" "}
        <a className="font-semibold underline" href="/api/study/records.csv" download>
          Download all records (CSV)
        </a>{" "}
        ·{" "}
        <a
          className="font-semibold underline"
          href={URL.createObjectURL(new Blob([JSON.stringify(full.summary, null, 2)], { type: "application/json" }))}
          download="hmmlab_monte_carlo_summary.json"
        >
          summary (JSON)
        </a>
      </Callout>

      <Card title="Design" subtitle="Truth θ = (α₀₁, β₀₁, α₁₀, β₁₀) = (−1, 0.8, −0.8, −0.6), π = (0.5, 0.5); covariates x_t ~ N(0, 1).">
        <Table
          head={["scenario", "T", "P(Y=1 | S=0, 1)", "attempted", "converged", "failure rate", "boundary hits", "boundary rate (of converged)", "mean runtime"]}
          rows={ORDER.map((id) => {
            const s = sum[id];
            return [
              SC_LABEL[id],
              s.T,
              s.separation === "high" ? "(0.15, 0.85)" : "(0.35, 0.65)",
              s.attempted,
              s.succeeded,
              `${pct(s.failure_rate)} (${s.failed}/${s.attempted})`,
              s.boundary_hits,
              `${pct(s.boundary_rate_among_successes)} (${s.boundary_hits}/${s.succeeded})`,
              s.runtime_s ? `${s.runtime_s.mean.toFixed(3)} s` : "—",
            ];
          })}
        />
        <p className="mt-2 text-xs text-muted">
          Failure rate is over all attempted fits; failed fits are kept in the records. Boundary hits (an estimate within 10⁻⁴ of ±8) are successful fits and are included in
          bias and RMSE below.
        </p>
      </Card>

      <Card title="Bias and RMSE" subtitle="Computed over converged fits, boundary hits included.">
        <div className="mb-2 text-sm">
          <Tex>{"\\text{bias} = \\frac{1}{n}\\sum_r (\\hat\\theta_r - \\theta),\\qquad \\text{RMSE} = \\sqrt{\\frac{1}{n}\\sum_r (\\hat\\theta_r - \\theta)^2}"}</Tex>
        </div>
        <Table
          head={["coefficient", "truth", ...ORDER.map((id) => `${SC_LABEL[id]}: bias / RMSE (n)`)]}
          rows={NAMES.map((n) => [
            PRETTY[n],
            fmtNum(truth[n], 2),
            ...ORDER.map((id) => {
              const c = sum[id].coefficients[n];
              return c.bias === null ? `undefined (n = 0)` : `${fmtNum(c.bias, 3)} / ${fmtNum(c.rmse, 3)} (${sum[id].succeeded})`;
            }),
          ])}
        />
      </Card>

      <Card
        title="Distributions of estimates"
        subtitle="Each point is one replicate; dashed lines mark the truth."
        actions={<Segmented label="Points shown" value={include} onChange={setInclude} options={[{ value: "all", label: "All converged" }, { value: "interior", label: "Excluding boundary hits" }]} />}
      >
        {include === "interior" && <p className="mb-2 text-xs text-muted">Display filter only: the summary tables always include boundary hits.</p>}
        <div className="grid gap-4 lg:grid-cols-2">
          {NAMES.map((n, k) => (
            <CoefPlot key={n} name={n} k={k} truth={truth[n]} recs={ok.filter((r) => include === "all" || !r.boundary)} />
          ))}
        </div>
      </Card>

      <Card title="Convergence diagnostics">
        <Diagnostics recs={recs} />
      </Card>

      <Card title="What the results show">
        <Discussion sum={sum} />
      </Card>
    </div>
  );
}

// Deterministic jitter so the figure is stable across renders.
function jitter(i: number) {
  const x = Math.sin(i * 12.9898) * 43758.5453;
  return (x - Math.floor(x) - 0.5) * 0.5;
}

function CoefPlot({ name, k, truth, recs }: { name: string; k: number; truth: number; recs: StudyRecord[] }) {
  const data = useMemo<PlotData[]>(() => {
    const pos = (r: StudyRecord) => ORDER.indexOf(r.scenario);
    const pts = (boundary: boolean): PlotData =>
      ({
        type: "scatter",
        mode: "markers",
        x: recs.filter((r) => r.boundary === boundary).map((r) => pos(r) + jitter(r.replicate * 7 + pos(r))),
        y: recs.filter((r) => r.boundary === boundary).map((r) => r.theta![k]),
        name: boundary ? "boundary hit (|estimate| = 8)" : "interior estimate",
        marker: boundary ? { size: 6, symbol: "diamond", color: "#f47230" } : { size: 4, color: "#1d4e89", opacity: 0.6 },
        hovertemplate: "estimate %{y:.3f}<extra></extra>",
      }) as PlotData;
    return [
      {
        type: "box",
        x: recs.map(pos),
        y: recs.map((r) => r.theta![k]),
        boxpoints: false,
        line: { color: "#14213d", width: 1.2 },
        fillcolor: "rgba(0,0,0,0)",
        name: "quartiles (all shown points)",
        hoverinfo: "skip",
        width: 0.6,
      } as PlotData,
      pts(false),
      pts(true),
    ];
  }, [recs, k]);
  const layout = useMemo<Partial<PlotLayout>>(
    () => ({
      xaxis: { tickvals: [0, 1, 2, 3], ticktext: ORDER.map((id) => SC_LABEL[id]), range: [-0.6, 3.6] },
      yaxis: { title: { text: `${PRETTY[name]} estimate` }, range: [-8.6, 8.6] },
      hovermode: "closest",
      showlegend: k === 0,
      legend: { orientation: "h", y: 1.14, x: 0 },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: truth, y1: truth, line: { color: "#c0392b", width: 1.5, dash: "dash" } }],
      annotations: [{ xref: "paper", x: 1, y: truth, text: `truth ${truth}`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 10, color: "#c0392b" } }],
      margin: { t: 10, r: 10, b: 40, l: 56 },
    }),
    [truth, name, k],
  );
  return (
    <div>
      <p className="text-sm font-semibold text-navy">
        {PRETTY[name]} <span className="font-normal text-muted">· navy dot = interior estimate, orange diamond = boundary hit</span>
      </p>
      <Plot data={data} layout={layout} height={300} ariaLabel={`Distribution of ${name} estimates by scenario`} />
    </div>
  );
}

function Diagnostics({ recs }: { recs: StudyRecord[] }) {
  const ok = recs.filter((r) => r.status === "converged" && r.loglik !== null && r.loglik_truth !== null);
  const gap = ok.map((r) => (r.loglik as number) - (r.loglik_truth as number));
  const neg = gap.filter((g) => g < -1e-6).length;
  const data = useMemo<PlotData[]>(
    () => [
      {
        type: "box",
        x: ok.map((r) => SC_LABEL[r.scenario]),
        y: gap,
        boxpoints: "all",
        jitter: 0.5,
        pointpos: 0,
        marker: { size: 4, color: "#1d4e89", opacity: 0.6 },
        line: { color: "#14213d", width: 1.2 },
        fillcolor: "rgba(0,0,0,0)",
        showlegend: false,
        hovertemplate: "%{x}<br>ℓ(θ̂) − ℓ(θ) = %{y:.3f}<extra></extra>",
      } as PlotData,
    ],
    [ok, gap],
  );
  const rtData = useMemo<PlotData[]>(
    () => [
      {
        type: "box",
        x: recs.map((r) => SC_LABEL[r.scenario]),
        y: recs.map((r) => r.runtime_s),
        boxpoints: "all",
        jitter: 0.5,
        pointpos: 0,
        marker: { size: 4, color: "#5b6478", opacity: 0.6 },
        line: { color: "#14213d", width: 1.2 },
        fillcolor: "rgba(0,0,0,0)",
        showlegend: false,
        hovertemplate: "%{x}<br>%{y:.3f} s<extra></extra>",
      } as PlotData,
    ],
    [recs],
  );
  const layout = (title: string): Partial<PlotLayout> => ({
    xaxis: { categoryorder: "array", categoryarray: ORDER.map((id) => SC_LABEL[id]) },
    yaxis: { title: { text: title } },
    hovermode: "closest",
    margin: { t: 10, r: 10, b: 40, l: 60 },
  });
  const gapLayout = useMemo(() => layout("ℓ(θ̂) − ℓ(true θ)"), []);
  const rtLayout = useMemo(() => layout("runtime per fit (s)"), []);
  const failed = recs.filter((r) => r.status !== "converged");
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div>
        <p className="text-sm font-semibold text-navy">Log-likelihood gain over the truth</p>
        <Plot data={data} layout={gapLayout} height={280} ariaLabel="Log likelihood at the estimate minus at the truth, by scenario" />
        <p className="text-xs leading-relaxed text-muted">
          A maximum-likelihood fit should never have lower likelihood than the true θ on the same data. {neg === 0 ? `All ${ok.length}` : `${ok.length - neg} of ${ok.length}`} converged
          fits satisfy ℓ(θ̂) ≥ ℓ(θ) (tolerance 10⁻⁶){neg > 0 ? `; ${neg} do not, which indicates a local optimum.` : ", so no fit is visibly stuck at a worse local optimum."}
        </p>
      </div>
      <div>
        <p className="text-sm font-semibold text-navy">Runtime per fit (three starts)</p>
        <Plot data={rtData} layout={rtLayout} height={280} ariaLabel="Runtime per fit by scenario" />
        <p className="text-xs text-muted">
          Failed fits: {failed.length}
          {failed.length > 0 && ` (${failed.map((r) => `${r.scenario} #${r.replicate}`).join(", ")})`}.
        </p>
      </div>
    </div>
  );
}

function Discussion({ sum }: { sum: Record<string, ScenarioSummary> }) {
  const meanRmse = (id: string) => {
    const v = NAMES.map((n) => sum[id].coefficients[n].rmse).filter((x): x is number => x !== null);
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
  };
  const r = Object.fromEntries(ORDER.map((id) => [id, meanRmse(id)]));
  const b = Object.fromEntries(ORDER.map((id) => [id, sum[id].boundary_rate_among_successes]));
  const lines: string[] = [];
  const cmp = (a: string, c: string, what: string) => {
    if (r[a] === null || r[c] === null) return;
    lines.push(`${what}: mean RMSE across the four coefficients goes from ${r[a]!.toFixed(3)} (${SC_LABEL[a]}) to ${r[c]!.toFixed(3)} (${SC_LABEL[c]}); boundary hits from ${pct(b[a])} to ${pct(b[c])}.`);
  };
  cmp("T100_low", "T500_low", "Longer sequences, low separation");
  cmp("T100_high", "T500_high", "Longer sequences, high separation");
  cmp("T100_low", "T100_high", "Higher separation at T = 100");
  cmp("T500_low", "T500_high", "Higher separation at T = 500");
  const lt = (a: string, c: string) => r[a] !== null && r[c] !== null && r[c]! < r[a]!;
  const lengthHelps = lt("T100_low", "T500_low") && lt("T100_high", "T500_high");
  const sepHelps = lt("T100_low", "T100_high") && lt("T500_low", "T500_high");
  const verdict =
    lengthHelps && sepHelps
      ? "In this study both a longer sequence and better-separated emissions reduced the average RMSE in every comparison."
      : `In this study a longer sequence ${lengthHelps ? "reduced" : "did not consistently reduce"} the average RMSE, and better separation ${sepHelps ? "reduced" : "did not consistently reduce"} it.`;
  return (
    <div className="text-sm leading-relaxed text-ink">
      <ul className="list-disc space-y-1 pl-5">
        {lines.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
      <p className="mt-3 text-muted">
        These sentences are generated from the committed summary, not written in advance. {verdict} With few or weakly informative observations, the transition slopes are poorly identified: the likelihood can be nearly flat or
        keep increasing toward ±8, so boundary estimates inflate RMSE and make the sampling distribution far from normal. Where the boundary rate is high (see the design
        table), bias and RMSE mostly reflect those boundary hits rather than a smooth sampling distribution around the truth.
      </p>
    </div>
  );
}
