import { useEffect, useMemo, useState } from "react";
import { api } from "../api/endpoints";
import { useRun } from "../api/useRun";
import { Plot, type PlotData, type PlotLayout } from "../components/Plot";
import { Tex } from "../components/Tex";
import { Button, Callout, Card, ErrorPanel, Loading, NumberField, PageHeader, Select, StaleNotice, Stat, StateTag, Table } from "../components/ui";
import { STATE_COLOR, STATE_SOFT } from "../lib/colors";
import { fmtLog, fmtNum, pct } from "../lib/format";
import type { ApplicationResponse } from "../types/api";

interface FitInputs {
  K: number;
  n_starts: number;
  max_iter: number;
  tol: number;
  seed: number;
  threshold_mm: number;
  start: string;
  end: string;
}
const DEFAULT_FIT: FitInputs = { K: 2, n_starts: 3, max_iter: 1000, tol: 1e-4, seed: 0, threshold_mm: 0, start: "2015-01-01", end: "2024-12-31" };

type Req = { kind: "default" } | { kind: "fit"; inputs: FitInputs };

async function execute(req: Req, requestId: string, signal: AbortSignal) {
  if (req.kind === "default") return api.weather({ requestId, signal });
  const i = req.inputs;
  return api.weatherFit({ K: i.K, n_starts: i.n_starts, max_iter: i.max_iter, tol: i.tol, seed: i.seed, threshold_mm: i.threshold_mm, start: i.start, end: i.end }, { requestId, signal });
}

export default function Application() {
  const run = useRun(execute);
  const [form, setForm] = useState<FitInputs>(DEFAULT_FIT);
  useEffect(() => {
    void run.run({ kind: "default" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const d = run.result;
  const committed: FitInputs | null = run.resultInputs?.kind === "fit" ? run.resultInputs.inputs : run.resultInputs ? DEFAULT_FIT : null;
  const stale = d !== null && committed !== null && JSON.stringify(committed) !== JSON.stringify(form);
  const dateOk = (s: string) => /^\d{4}-\d{2}-\d{2}$/.test(s);
  const valid = dateOk(form.start) && dateOk(form.end) && form.start < form.end && form.threshold_mm >= 0 && Number.isInteger(form.max_iter) && form.max_iter >= 1 && form.max_iter <= 1000 && form.tol > 0;

  return (
    <div>
      <PageHeader eyebrow="Lab 5" title="Real-world Application: wet and dry spells in Ann Arbor">
        Ten years of daily precipitation from the NOAA weather station on the University of Michigan campus. Each day is encoded as wet or dry and a two-state HMM is
        fitted with the same Baum–Welch, Forward–Backward and Viterbi code used in Labs 1 and 3. The hidden states are regimes the model finds useful, not measured labels.
      </PageHeader>
      {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
      {!d && run.loading && <Loading label="Loading the dataset and fit…" />}
      {d && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
          <div className="flex flex-col gap-4">
            <Card title="Refit" subtitle="The page opens with a precomputed fit of the full decade using the default settings.">
              <div className="grid grid-cols-2 gap-3">
                <label className="col-span-1 flex flex-col gap-1 text-sm font-medium">
                  First day
                  <input type="date" min="2015-01-01" max="2024-12-31" value={form.start} onChange={(e) => setForm({ ...form, start: e.target.value })} className="rounded-md border border-line px-2 py-1.5 font-mono text-sm" />
                </label>
                <label className="col-span-1 flex flex-col gap-1 text-sm font-medium">
                  Last day
                  <input type="date" min="2015-01-01" max="2024-12-31" value={form.end} onChange={(e) => setForm({ ...form, end: e.target.value })} className="rounded-md border border-line px-2 py-1.5 font-mono text-sm" />
                </label>
                <Select
                  label="Wet-day threshold"
                  value={form.threshold_mm}
                  options={[{ value: 0, label: "> 0 mm (any measurable)" }, { value: 1, label: "> 1 mm" }, { value: 2.5, label: "> 2.5 mm" }, { value: 10, label: "> 10 mm" }]}
                  onChange={(v) => setForm({ ...form, threshold_mm: v })}
                  hint="A day is wet when recorded precipitation exceeds this amount. Trace amounts are recorded as 0 mm and count as dry."
                />
                <NumberField label="Starts" value={form.n_starts} min={1} max={10} step={1} integer onChange={(v) => setForm({ ...form, n_starts: v })} />
                <NumberField label="Max iterations" value={form.max_iter} min={1} max={1000} step={1} integer onChange={(v) => setForm({ ...form, max_iter: v })} />
                <NumberField label="Tolerance" value={form.tol} min={1e-12} max={1} step={1e-5} onChange={(v) => setForm({ ...form, tol: v })} />
              </div>
              <p className="mt-2 text-xs text-muted">Measured on the development machine: refitting one year took about 2 s; the full decade took about 42 s (see docs/performance.md). Shorter ranges are faster.</p>
              <div className="mt-3 flex flex-wrap gap-2">
                <Button onClick={() => void run.run({ kind: "fit", inputs: form })} disabled={!valid} busy={run.loading}>
                  Refit model
                </Button>
                <Button variant="ghost" onClick={() => { setForm(DEFAULT_FIT); void run.run({ kind: "default" }); }}>
                  Restore default fit
                </Button>
              </div>
            </Card>
            <Provenance d={d} />
          </div>
          <div className="flex min-w-0 flex-col gap-4">
            <StaleNotice show={stale} />
            {run.loading && <Loading label="Fitting; the results below are from the previous fit." />}
            <Results d={d} />
          </div>
        </div>
      )}
    </div>
  );
}

function regimeName(d: ApplicationResponse, k: number) {
  const p = d.params.B[k][1];
  return `Regime ${k}: P(wet) = ${p.toFixed(3)}`;
}

function Results({ d }: { d: ApplicationResponse }) {
  const K = d.params.A.length;
  const years = useMemo(() => Array.from(new Set(d.dates.map((s) => s.slice(0, 4)))), [d.dates]);
  const [year, setYear] = useState(years[years.length - 1]);
  useEffect(() => {
    if (!years.includes(year)) setYear(years[years.length - 1]);
  }, [years, year]);
  const idx = useMemo(() => d.dates.map((s, i) => (s.startsWith(year) ? i : -1)).filter((i) => i >= 0), [d.dates, year]);
  const dates = idx.map((i) => d.dates[i]);
  const best = d.fit.starts[d.fit.best_start];

  const precip = useMemo<PlotData[]>(() => {
    const out: PlotData[] = [];
    if (d.viterbi) {
      for (let k = 0; k < K; k++) {
        out.push({
          x: dates,
          y: idx.map((i) => (d.viterbi![i] === k ? Math.max(1, ...idx.map((j) => d.prcp_mm[j])) : null)),
          type: "bar",
          name: `Viterbi: ${regimeName(d, k)}`,
          marker: { color: STATE_SOFT[k] },
          width: 86400000,
          hoverinfo: "skip",
        } as PlotData);
      }
    }
    out.push({ x: dates, y: idx.map((i) => d.prcp_mm[i]), type: "bar", name: "precipitation (mm)", marker: { color: "#14213d" }, width: 60000000, hovertemplate: "%{x}: %{y} mm<extra></extra>" } as PlotData);
    return out;
  }, [d, idx, dates, K]);
  const precipLayout = useMemo<Partial<PlotLayout>>(() => ({ barmode: "overlay", bargap: 0, xaxis: { type: "date" }, yaxis: { title: { text: "daily precipitation (mm)" } }, hovermode: "closest", legend: { orientation: "h", y: 1.15 } }), []);

  const probs = useMemo<PlotData[]>(() => {
    const out: PlotData[] = [
      { x: dates, y: idx.map((i) => d.smoothed[i][K - 1]), name: `smoothed P(regime ${K - 1} | all days)`, mode: "lines", line: { color: STATE_COLOR[K - 1], width: 1.8 } },
      { x: dates, y: idx.map((i) => d.filtered[i][K - 1]), name: `filtered P(regime ${K - 1} | days so far)`, mode: "lines", line: { color: "#5b6478", width: 1, dash: "dot" } },
      { x: dates, y: idx.map((i) => (d.obs[i] ? 1.06 : -0.06)), name: "observed: wet (top) / dry (bottom)", mode: "markers", marker: { symbol: "line-ns-open", size: 6, color: "#14213d" } },
    ];
    return out;
  }, [d, idx, dates, K]);
  const probLayout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { type: "date" }, yaxis: { range: [-0.12, 1.12], title: { text: "probability" } }, legend: { orientation: "h", y: 1.15 } }), []);

  const durations = d.expected_duration_days;
  const counts = Array.from({ length: K }, (_, k) => (d.viterbi ?? []).filter((s) => s === k).length);

  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Days" value={d.n_days.toLocaleString()} note={`${d.dates[0]} to ${d.dates[d.dates.length - 1]}`} />
        <Stat label="Wet days" value={pct(d.wet_fraction)} note={`precipitation > ${d.threshold_mm} mm`} />
        <Stat label="Log likelihood" value={fmtLog(d.fit.loglik, 2)} note={`best of ${d.fit.starts.length} starts`} />
        <Stat label="EM status" value={d.fit.status} note={`${d.fit.iterations} iterations, tol ${d.fit.settings.tol}`} />
      </div>
      {d.fit.status !== "converged" && (
        <Callout tone="warn" title="EM stopped at the iteration limit">
          {d.fit.message}. The likelihood was still increasing slowly; estimates near 0 or 1 often converge this slowly.
        </Callout>
      )}

      {d.params.B.some((row) => row[1] < 0.01 || row[1] > 0.99) && (
        <Callout tone="info" title="One regime is nearly deterministic">
          {d.params.B.map((row, k) => (row[1] < 0.01 || row[1] > 0.99 ? `Regime ${k} has estimated P(wet) = ${row[1].toFixed(4)}. ` : "")).join("")}
          A single wet or dry day then almost determines the regime, so the smoothed probabilities jump with the observations. In this fit the HMM mainly describes how wet
          and dry days cluster in runs (the expected stays below), rather than uncovering a hidden weather type that differs from the observation itself.
        </Callout>
      )}
      <Card title="Estimated transition matrix" subtitle="States are ordered by estimated wet-day probability; the names describe the fit, not verified weather systems.">
        <div className="grid gap-4 md:grid-cols-2">
          <Table
            head={["from \\ to", ...Array.from({ length: K }, (_, k) => <StateTag key={k} k={k} label={`regime ${k}`} />)]}
            rows={d.params.A.map((row, i) => [<StateTag key={i} k={i} label={`regime ${i}`} />, ...row.map((v) => fmtNum(v, 4))])}
          />
          <Table
            head={["regime", "P(wet)", "P(dry)", "π", "expected stay", "Viterbi days"]}
            rows={d.params.B.map((row, k) => [
              <StateTag key={k} k={k} label={`regime ${k}`} />,
              fmtNum(row[1], 4),
              fmtNum(row[0], 4),
              fmtNum(d.params.pi[k], 3),
              durations[k] === null ? "∞ (absorbing)" : `${fmtNum(durations[k], 2)} days`,
              counts[k],
            ])}
          />
        </div>
        <p className="mt-3 text-sm text-muted">
          Expected stay <Tex>{"1/(1-A_{ii})"}</Tex> is the mean of the geometric sojourn time implied by the fitted transition probabilities.
        </p>
      </Card>

      <Card
        title="Daily precipitation and decoded regimes"
        subtitle="Shaded columns show the Viterbi regime for each day; dark bars are the recorded amounts."
        actions={<Select label="Year" value={year} options={years.map((y) => ({ value: y, label: y }))} onChange={setYear} />}
      >
        <div className="mb-2 flex flex-wrap gap-4 text-sm">
          {Array.from({ length: K }, (_, k) => (
            <span key={k} className="inline-flex items-center gap-1.5">
              <span className="inline-block h-3 w-5 rounded-sm" style={{ background: STATE_SOFT[k], border: `1px solid ${STATE_COLOR[k]}` }} />
              {regimeName(d, k)}
            </span>
          ))}
        </div>
        <Plot data={precip} layout={precipLayout} height={300} ariaLabel={`Daily precipitation and decoded regimes in ${year}`} />
      </Card>

      <Card title={`Posterior probability of regime ${K - 1}`} subtitle="Smoothing uses every day in the range, including later days; filtering uses only days up to t.">
        <Plot data={probs} layout={probLayout} height={300} ariaLabel={`Smoothed and filtered regime probabilities in ${year}`} />
      </Card>

      <Card title="EM starts">
        <Table
          head={["start", "status", "iterations", "final log likelihood", "decreases"]}
          rows={d.fit.starts.map((s, k) => [k + (k === d.fit.best_start ? " ★" : ""), s.status, s.iterations, fmtLog(s.final_loglik, 4), s.decreases.length])}
        />
        {d.fit.starts.some((s) => s.final_loglik !== null && best.final_loglik !== null && best.final_loglik - s.final_loglik > 1) && (
          <p className="mt-2 text-sm text-muted">
            At least one start stopped at a clearly lower likelihood. EM only guarantees a local maximum (or a stationary point), which is why several starts are run and the
            best is kept.
          </p>
        )}
      </Card>

      <Card title="How to read this model">
        <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed">
          <li>
            The fitted regimes are summaries of persistence in the wet/dry sequence. The labels “regime 0” and “regime {K - 1}” come from the estimated wet-day probabilities, not from
            meteorological measurements, so they should not be read as verified storm or drought periods.
          </li>
          <li>Binary encoding discards rainfall amounts: a 0.3 mm drizzle and a 40 mm storm are both “wet”. Changing the threshold changes the data the model sees.</li>
          <li>
            Smoothed probabilities and the Viterbi path condition on the whole decade, including days after t. They are retrospective descriptions, not forecasts. Only the
            filtered probability uses information available at day t.
          </li>
          <li>
            A two-state homogeneous HMM ignores seasonality; the regimes partly absorb seasonal differences in rain frequency. Comparing fits for different date ranges shows
            how stable the estimates are.
          </li>
        </ul>
      </Card>
    </>
  );
}

function Provenance({ d }: { d: ApplicationResponse }) {
  const p = d.provenance;
  return (
    <Card title="Data provenance">
      <dl className="space-y-2 text-sm">
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Source</dt>
          <dd>NOAA NCEI, Global Historical Climatology Network – Daily (GHCN-Daily)</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Station</dt>
          <dd>
            {p.station_name} ({p.station})
          </dd>
        </div>
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Retrieved</dt>
          <dd>
            {p.retrieved} from <a className="break-all underline" href={p.url}>{p.url}</a>
          </dd>
        </div>
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Date range</dt>
          <dd>
            {p.date_range[0]} to {p.date_range[1]}, every day present
          </dd>
        </div>
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Terms</dt>
          <dd>{p.license}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Citation</dt>
          <dd className="text-xs leading-relaxed">{p.citation}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold uppercase tracking-wide text-muted">Preprocessing</dt>
          <dd className="text-xs leading-relaxed">
            Rows sorted by date; checked for duplicates, missing days and negative values; PRCP converted from tenths of mm to mm; wet = precipitation above the threshold.{" "}
            {p.n_trace_days} days have a trace flag (recorded as 0 mm, counted as dry). Raw file SHA-256 <span className="break-all font-mono">{p.raw_sha256.slice(0, 16)}…</span>.
            Reproduce with <code>python scripts/fetch_weather.py</code>.
          </dd>
        </div>
      </dl>
      <p className="mt-3 text-xs leading-relaxed text-muted">
        Why weather and not a stock index: common broad-market index series carry vendor copyrights that do not allow redistribution, and the deployed app must not depend on a
        live external API. GHCN-Daily is a U.S. Government work that can be bundled. A local-only market example can be fetched with <code>scripts/fetch_market.py</code>.
      </p>
    </Card>
  );
}
