import { useMemo, useState } from "react";
import { api } from "../api/endpoints";
import { useRun } from "../api/useRun";
import { Plot, type PlotData, type PlotLayout } from "../components/Plot";
import { Tex } from "../components/Tex";
import { Button, Callout, Card, ErrorPanel, Loading, NumberField, PageHeader, Segmented, StaleNotice, Stat } from "../components/ui";
import { fmtLog, fmtNum, range } from "../lib/format";
import type { StabilityResponse, TwoStateParams } from "../types/api";
import { PRESET_PARAMS } from "./ModelInference";

type Scenario = "long" | "short" | "impossible" | "custom";
interface Inputs {
  scenario: Scenario;
  params: TwoStateParams;
  T: number;
  seed: number;
  obs?: number[];
}

const DETERMINISTIC: TwoStateParams = { p_init1: 0, switch01: 0, switch10: 1, emit1_s0: 0, emit1_s1: 1 };
const SCENARIOS: Record<Exclude<Scenario, "custom">, Inputs> = {
  long: { scenario: "long", params: PRESET_PARAMS, T: 2000, seed: 615 },
  short: { scenario: "short", params: PRESET_PARAMS, T: 50, seed: 615 },
  impossible: { scenario: "impossible", params: DETERMINISTIC, T: 4, seed: 0, obs: [0, 0, 1, 0] },
};

async function execute(i: Inputs, requestId: string, signal: AbortSignal) {
  return api.stability(i.obs ? { params: i.params, obs: i.obs } : { params: i.params, T: i.T, seed: i.seed }, { requestId, signal });
}

export default function Numerical() {
  const [scenario, setScenario] = useState<Scenario>("long");
  const [custom, setCustom] = useState<Inputs>({ scenario: "custom", params: PRESET_PARAMS, T: 5000, seed: 1 });
  const run = useRun(execute);
  const inputs: Inputs = scenario === "custom" ? custom : SCENARIOS[scenario];
  const validCustom = Object.values(custom.params).every((v) => v >= 0 && v <= 1) && Number.isInteger(custom.T) && custom.T >= 1 && custom.T <= 5000 && Number.isInteger(custom.seed) && custom.seed >= 0;
  const canRun = scenario !== "custom" || validCustom;
  const r = run.result;
  const stale = r !== null && JSON.stringify(run.resultInputs) !== JSON.stringify(inputs);

  return (
    <div>
      <PageHeader eyebrow="Lab 2" title="Numerical Computing">
        The likelihood of a long sequence is a product of thousands of probabilities. In ordinary floating point it eventually rounds to exactly 0
        even though the true value is positive. Both recursions below run on exactly the same model and the same seeded observations.
      </PageHeader>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
        <div className="flex flex-col gap-4">
          <Card title="Scenario">
            <div className="flex flex-col gap-3">
              <Segmented
                label="Scenario"
                value={scenario}
                onChange={setScenario}
                options={[
                  { value: "long", label: "Long" },
                  { value: "short", label: "Short" },
                  { value: "impossible", label: "Impossible" },
                  { value: "custom", label: "Custom" },
                ]}
              />
              <p className="text-sm leading-relaxed text-muted">
                {scenario === "long" && "Preset model (π=(0.5,0.5), switching 0.1/0.1, P(Y=1|S)=(0.2,0.8)), T = 2000, seed 615. Every observation has positive probability."}
                {scenario === "short" && "Same model, T = 50: both recursions should agree to rounding error."}
                {scenario === "impossible" && "A deterministic model that starts in state 0, never leaves it and always emits 0, with observations 0 0 1 0. The likelihood is mathematically zero from t = 3."}
                {scenario === "custom" && "Choose any two-state model, length up to 5000 and seed."}
              </p>
              {scenario === "custom" && (
                <div className="grid grid-cols-2 gap-3">
                  {(
                    [
                      ["p_init1", "P(S₁=1)"],
                      ["switch01", "P(0→1)"],
                      ["switch10", "P(1→0)"],
                      ["emit1_s0", "P(Y=1|S=0)"],
                      ["emit1_s1", "P(Y=1|S=1)"],
                    ] as [keyof TwoStateParams, string][]
                  ).map(([k, l]) => (
                    <NumberField key={k} label={l} value={custom.params[k]} min={0} max={1} onChange={(v) => setCustom({ ...custom, params: { ...custom.params, [k]: v } })} />
                  ))}
                  <NumberField label="Length T" value={custom.T} min={1} max={5000} step={1} integer onChange={(v) => setCustom({ ...custom, T: v })} />
                  <NumberField label="Seed" value={custom.seed} min={0} max={4294967295} step={1} integer onChange={(v) => setCustom({ ...custom, seed: v })} />
                </div>
              )}
              <div>
                <Button onClick={() => void run.run(inputs)} disabled={!canRun} busy={run.loading}>
                  Run comparison
                </Button>
              </div>
            </div>
          </Card>
          <Card title="Two recursions">
            <p className="text-sm text-muted">Naive, in probability space:</p>
            <Tex block>{"\\alpha_t(j) = B_{j,y_t}\\sum_i \\alpha_{t-1}(i)A_{t-1}[i,j],\\quad P(y_{1:t})=\\sum_j \\alpha_t(j)"}</Tex>
            <p className="text-sm text-muted">Stable, in log space:</p>
            <Tex block>{"a_t(j) = e_t(j) + \\operatorname{LSE}_i\\big(a_{t-1}(i)+\\log A_{t-1}[i,j]\\big)"}</Tex>
            <p className="mt-2 text-sm leading-relaxed text-muted">
              Doubles cannot represent positive numbers below about <Tex>{"4.9\\times10^{-324}"}</Tex> (log ≈ −744.4). Values below{" "}
              <Tex>{"2.2\\times10^{-308}"}</Tex> (log ≈ −708.4) are <em>subnormal</em> and already lose precision.
            </p>
          </Card>
        </div>

        <div className="flex min-w-0 flex-col gap-4">
          {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
          {!r && !run.loading && !run.error && (
            <Callout tone="info" title="Ready">
              Pick a scenario and press <strong>Run comparison</strong>. The long preset shows underflow; the impossible preset shows a true zero.
            </Callout>
          )}
          {!r && run.loading && <Loading label="Running both recursions…" />}
          {r && (
            <>
              <StaleNotice show={stale} />
              {run.loading && <Loading label="Computing; showing the previous comparison." />}
              <Results r={r} />
            </>
          )}
          <LseCard r={r} />
        </div>
      </div>
    </div>
  );
}

function Results({ r }: { r: StabilityResponse }) {
  const ts = range(r.T);
  const data = useMemo<PlotData[]>(() => {
    const d: PlotData[] = [
      { x: ts, y: r.log_prefix, name: "stable log-space log P(y₁:ₜ)", mode: "lines", connectgaps: false, line: { color: "#14213d", width: 2.5 } },
      { x: ts, y: r.naive_log_prefix, name: "log of naive P(y₁:ₜ) (gap = exactly 0.0)", mode: "lines", connectgaps: false, line: { color: "#f47230", width: 2, dash: "dash" } },
      { x: [1, r.T], y: [r.tiny_log, r.tiny_log], name: "log(smallest normal double) ≈ −708.4", mode: "lines", line: { color: "#8a93a6", width: 1, dash: "dot" }, hoverinfo: "skip" },
      { x: [1, r.T], y: [r.min_subnormal_log, r.min_subnormal_log], name: "log(smallest subnormal) ≈ −744.4", mode: "lines", line: { color: "#5b6478", width: 1, dash: "longdash" }, hoverinfo: "skip" },
    ];
    if (r.first_underflow_t)
      d.push({ x: [r.first_underflow_t], y: [r.log_prefix[r.first_underflow_t - 1]], name: `first underflow, t = ${r.first_underflow_t}`, mode: "markers", marker: { symbol: "x", size: 13, color: "#c0392b", line: { width: 2, color: "#c0392b" } } });
    return d;
  }, [r, ts]);
  const layout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: "time t" } }, yaxis: { title: { text: "natural log of P(y₁:ₜ)" } }, legend: { orientation: "h", y: -0.25 } }), []);
  const tU = r.first_underflow_t;
  const tI = r.first_impossible_t;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Sequence length" value={r.T} />
        <Stat label="First subnormal (naive)" value={r.first_subnormal_t ?? "none"} note="precision loss begins" />
        <Stat label="First underflow" value={tU ?? "none"} note="naive = 0, stable finite" />
        <Stat label="First true zero" value={tI ?? "none"} note="stable = −∞" />
      </div>
      {tU !== null && (
        <Callout tone="warn" title={`Numerical underflow at t = ${tU}`}>
          The naive product became exactly 0.0 at t = {tU}, but the stable log likelihood there is {fmtLog(r.log_prefix[tU - 1], 2)}: the probability is about 10
          <sup>{fmtNum((r.log_prefix[tU - 1] ?? 0) / Math.LN10, 1)}</sup>, tiny but positive. From then on the naive method reports zero for every longer prefix. The
          two methods agree (relative error ≤ 10⁻⁹ on the log scale) for the first {r.agree_until_t} times.
        </Callout>
      )}
      {tI !== null && (
        <Callout tone="info" title={`Mathematical zero at t = ${tI}`}>
          Here both methods return zero, and correctly so: the observation at t = {tI} is impossible under the model, so log P(y₁:ₜ) = −∞ exactly. Adding a small
          epsilon would hide this fact and invent probability for an impossible event. Gaps in the plot mark −∞.
        </Callout>
      )}
      {tU === null && tI === null && (
        <Callout tone="ok" title="No underflow">
          All {r.T} prefix likelihoods are representable; the two recursions agree for the first {r.agree_until_t} of {r.T} times (relative tolerance 10⁻⁹ on the log
          scale).
        </Callout>
      )}
      <Card title="Log likelihood of each prefix" subtitle="The naive curve stops where its value rounds to 0.0 (log 0 = −∞ is not plotted).">
        <Plot data={data} layout={layout} height={380} ariaLabel="Stable and naive log likelihood of each prefix over time" />
      </Card>
    </>
  );
}

function LseCard({ r }: { r: StabilityResponse | null }) {
  const ex = r?.lse_example;
  return (
    <Card title="Why log-sum-exp works" subtitle="A worked example with three log terms.">
      {ex ? (
        <div className="text-sm">
          <p className="text-muted">
            Suppose three paths have log probabilities <span className="font-mono">{ex.values.map((v) => fmtLog(v, 1)).join(", ")}</span>. Exponentiating first fails:
          </p>
          <Tex block>{`\\log\\big(e^{-1000} + e^{-1001} + e^{-1002.5}\\big) \\to \\log(0 + 0 + 0) = -\\infty`}</Tex>
          <p className="text-muted">Shifting by the maximum m = {fmtLog(ex.max, 1)} keeps every exponent near zero:</p>
          <Tex block>{`m + \\log\\big(e^{0} + e^{-1} + e^{-2.5}\\big) = -1000 + \\log(${(ex.shifted_sum ?? 0).toFixed(4)}) = ${(ex.stable_result ?? 0).toFixed(4)}`}</Tex>
          <p className="text-muted">
            The identity <Tex>{"\\log\\sum_i e^{c_i} = m + \\log\\sum_i e^{c_i - m}"}</Tex> is exact; it only changes which numbers the computer has to represent.
            Terms with <Tex>{"c_i=-\\infty"}</Tex> contribute exactly 0, and if every term is <Tex>{"-\\infty"}</Tex> the result is <Tex>{"-\\infty"}</Tex>.
          </p>
        </div>
      ) : (
        <p className="text-sm text-muted">Run a comparison to load the example computed by the server.</p>
      )}
    </Card>
  );
}
