import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api/endpoints";
import { useRun } from "../api/useRun";
import { Plot, type PlotData, type PlotLayout } from "../components/Plot";
import { Recurrence } from "../components/Recurrence";
import { Tex } from "../components/Tex";
import { nodeValue, Trellis } from "../components/Trellis";
import { Button, Callout, Card, ErrorPanel, Loading, NumberField, PageHeader, Segmented, StaleNotice, Stat, StateTag } from "../components/ui";
import { STATE_COLOR, STATE_DASH, STATE_SYMBOL, TRUTH_COLOR } from "../lib/colors";
import { parseCsv, type ParsedCsv } from "../lib/csv";
import { col, fmtLog, fmtNum, range } from "../lib/format";
import { clampSelection, WINDOW, windowStartFor, type Selection, type View } from "../lib/selection";
import type { InferenceResponse, TwoStateParams } from "../types/api";

export const PRESET_PARAMS: TwoStateParams = { p_init1: 0.5, switch01: 0.1, switch10: 0.1, emit1_s0: 0.2, emit1_s1: 0.8 };
export const PRESET_OBS = [0, 1, 1, 1, 1];
const DEFAULT_THETA = [-1, 0.8, -0.8, -0.6];

type Source = "preset" | "simulate" | "upload";
type RunInput =
  | { kind: "preset" }
  | { kind: "simulate"; params: TwoStateParams; T: number; seed: number }
  | { kind: "upload"; params: TwoStateParams; data: ParsedCsv; theta: number[] | null; fileName: string };

interface Committed {
  input: RunInput;
  params: TwoStateParams;
  obs: number[];
  states: number[] | null; // simulated truth or validated uploaded states
  statesLabel: string | null;
  covariate: number[] | null;
  inf: InferenceResponse;
}

const VIEWS: { value: View; label: string }[] = [
  { value: "forward", label: "Forward" },
  { value: "backward", label: "Backward" },
  { value: "smoothing", label: "Smoothing" },
  { value: "viterbi", label: "Viterbi" },
];

const validProb = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1;

async function execute(input: RunInput, requestId: string, signal: AbortSignal): Promise<Committed> {
  if (input.kind === "preset") {
    const inf = await api.inference({ params: PRESET_PARAMS, obs: PRESET_OBS }, { requestId, signal });
    return { input, params: PRESET_PARAMS, obs: PRESET_OBS, states: null, statesLabel: null, covariate: null, inf };
  }
  if (input.kind === "simulate") {
    const sim = await api.simulate({ params: input.params, T: input.T, seed: input.seed }, { requestId: `${requestId}-sim`, signal });
    const inf = await api.inference({ params: input.params, obs: sim.obs }, { requestId, signal });
    return { input, params: input.params, obs: sim.obs, states: sim.states, statesLabel: "Simulated truth", covariate: null, inf };
  }
  const cov = input.data.covariate && input.theta ? { x: input.data.covariate, theta: input.theta } : undefined;
  const inf = await api.inference({ params: input.params, obs: input.data.obs, covariate: cov }, { requestId, signal });
  return {
    input,
    params: input.params,
    obs: input.data.obs,
    states: input.data.states,
    statesLabel: input.data.states ? "Uploaded states (supplied, not inferred)" : null,
    covariate: input.data.covariate,
    inf,
  };
}

export default function ModelInference() {
  const [source, setSource] = useState<Source>("preset");
  const [params, setParams] = useState<TwoStateParams>(PRESET_PARAMS);
  const [T, setT] = useState(12);
  const [seed, setSeed] = useState(615);
  const [upload, setUpload] = useState<{ data: ParsedCsv; fileName: string } | null>(null);
  const [uploadErr, setUploadErr] = useState<string | null>(null);
  const [theta, setTheta] = useState<number[]>(DEFAULT_THETA);

  const [view, setView] = useState<View>("smoothing");
  const [sel, setSel] = useState<Selection>({ t: 1, state: 1 });
  const [windowStart, setWindowStart] = useState(1);
  const [reveal, setReveal] = useState(false);
  const [step, setStep] = useState<number | null>(null);
  const [traceback, setTraceback] = useState<number | null>(null);

  const run = useRun(execute);
  const c = run.result;

  useEffect(() => {
    void run.run({ kind: "preset" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Reset stepping when a new result arrives; keep selection but clamp it.
  useEffect(() => {
    if (!c) return;
    setStep(null);
    setTraceback(null);
    setSel((s) => clampSelection(s, c.inf.T, c.inf.K));
    setWindowStart(1);
  }, [c]);

  const select = useCallback(
    (s: Selection) => {
      if (!c) return;
      const next = clampSelection(s, c.inf.T, c.inf.K);
      setSel(next);
      setWindowStart((w) => windowStartFor(next.t, c.inf.T, w));
    },
    [c],
  );

  const paramsValid = Object.values(params).every(validProb);
  const simValid = paramsValid && Number.isInteger(T) && T >= 1 && T <= 30 && Number.isInteger(seed) && seed >= 0;
  const thetaValid = theta.every((v) => Number.isFinite(v));

  const pendingInput: RunInput | null =
    source === "preset"
      ? { kind: "preset" }
      : source === "simulate"
        ? simValid
          ? { kind: "simulate", params, T, seed }
          : null
        : upload && paramsValid && thetaValid
          ? { kind: "upload", params, data: upload.data, theta: upload.data.covariate ? theta : null, fileName: upload.fileName }
          : null;

  const stale = useMemo(() => {
    if (!c || !pendingInput) return false;
    return JSON.stringify(pendingInput) !== JSON.stringify(c.input);
  }, [c, pendingInput]);

  const onFile = async (f: File | undefined) => {
    setUploadErr(null);
    if (!f) return;
    try {
      const text = await f.text();
      const data = parseCsv(text);
      if (data.covariate && data.obs.length < 2) throw new Error("A covariate file needs at least two rows.");
      setUpload({ data, fileName: f.name });
    } catch (err) {
      setUpload(null);
      setUploadErr((err as Error).message);
    }
  };

  const inf = c?.inf;
  const truthShown = Boolean(c?.states && reveal);

  return (
    <div>
      <PageHeader eyebrow="Lab 1" title="Model & Inference">
        A two-state hidden Markov model with binary observations. Choose data, then explore four dynamic-programming recursions on the same
        trellis. Click any node or table cell (or use the arrow keys on the trellis) to see its recurrence with the actual numbers.
      </PageHeader>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
        {/* ---------------------------------------------------------- inputs */}
        <div className="flex flex-col gap-4">
          <Card title="Data" subtitle="Editable inputs. Results update only when you press the run button.">
            <Segmented
              label="Data source"
              value={source}
              onChange={setSource}
              options={[
                { value: "preset", label: "Preset" },
                { value: "simulate", label: "Simulate" },
                { value: "upload", label: "Upload CSV" },
              ]}
            />
            <div className="mt-4 flex flex-col gap-3">
              {source === "preset" && (
                <p className="text-sm text-muted">
                  <Tex>{"\\pi=(0.5,0.5)"}</Tex>, switching probabilities 0.1 and 0.1, <Tex>{"P(Y=1\\mid S=0,1)=(0.2,0.8)"}</Tex>, observations{" "}
                  <span className="font-mono">0 1 1 1 1</span>. At time 1 filtering sees only <span className="font-mono">y₁ = 0</span>; smoothing also uses the four 1s that follow.
                </p>
              )}
              {source !== "preset" && (
                <>
                  <NumberField label={<>Initial <Tex>{"P(S_1=1)"}</Tex></>} value={params.p_init1} min={0} max={1} onChange={(v) => setParams({ ...params, p_init1: v })} hint="π₀ = 1 − P(S₁ = 1) is derived." />
                  <div className="grid grid-cols-2 gap-3">
                    <NumberField label={<Tex>{"P(0\\to 1)"}</Tex>} value={params.switch01} min={0} max={1} onChange={(v) => setParams({ ...params, switch01: v })} hint="Switching probability out of state 0: A[0,1]. A[0,0] = 1 − A[0,1]." />
                    <NumberField label={<Tex>{"P(1\\to 0)"}</Tex>} value={params.switch10} min={0} max={1} onChange={(v) => setParams({ ...params, switch10: v })} hint="Switching probability out of state 1: A[1,0]." />
                    <NumberField label={<Tex>{"P(Y{=}1\\mid S{=}0)"}</Tex>} value={params.emit1_s0} min={0} max={1} onChange={(v) => setParams({ ...params, emit1_s0: v })} hint="Emission probability of a 1 in state 0." />
                    <NumberField label={<Tex>{"P(Y{=}1\\mid S{=}1)"}</Tex>} value={params.emit1_s1} min={0} max={1} onChange={(v) => setParams({ ...params, emit1_s1: v })} hint="Emission probability of a 1 in state 1." />
                  </div>
                </>
              )}
              {source === "simulate" && (
                <div className="grid grid-cols-2 gap-3">
                  <NumberField label="Length T" value={T} min={1} max={30} step={1} integer onChange={setT} hint="1–30 so the whole trellis stays readable." />
                  <NumberField label="Seed" value={seed} min={0} max={4294967295} step={1} integer onChange={setSeed} hint="Same seed and parameters give the same sequence." />
                </div>
              )}
              {source === "upload" && (
                <div className="flex flex-col gap-2">
                  <label className="text-sm font-medium">
                    CSV file
                    <input
                      type="file"
                      accept=".csv,text/csv"
                      onChange={(e) => void onFile(e.target.files?.[0])}
                      className="mt-1 block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-navy file:px-3 file:py-1.5 file:text-sm file:font-semibold file:text-white"
                    />
                  </label>
                  <p className="text-xs leading-relaxed text-muted">
                    Required column <code>observation</code> (0/1). Optional <code>covariate</code> (finite numbers) and <code>state</code> (0/1, shown only as supplied labels).
                    Rows keep their order. The file is parsed in your browser; only the validated numeric arrays are sent to the server, which does not store them.
                  </p>
                  {uploadErr && <Callout tone="error">{uploadErr}</Callout>}
                  {upload && (
                    <Callout tone="ok" title={upload.fileName}>
                      {upload.data.obs.length} rows{upload.data.covariate ? ", with covariate" : ""}
                      {upload.data.states ? ", with supplied states" : ""}.
                      {upload.data.obs.length > WINDOW && ` The trellis shows a window of ${WINDOW} times.`}
                    </Callout>
                  )}
                  {upload?.data.covariate && (
                    <div className="rounded-lg border border-line p-3">
                      <p className="mb-2 text-xs leading-relaxed text-muted">
                        With a covariate, switching probabilities become <Tex>{"q_{01,t}=\\operatorname{logit}^{-1}(\\alpha_{01}+\\beta_{01}x_t)"}</Tex> and{" "}
                        <Tex>{"q_{10,t}=\\operatorname{logit}^{-1}(\\alpha_{10}+\\beta_{10}x_t)"}</Tex>. Row t's covariate controls the transition from t to t+1; the
                        last row has no outgoing transition. The switching inputs above are then ignored.
                      </p>
                      <div className="grid grid-cols-2 gap-2">
                        {["α₀₁", "β₀₁", "α₁₀", "β₁₀"].map((n, k) => (
                          <NumberField key={n} label={n} value={theta[k]} min={-8} max={8} step={0.1} onChange={(v) => setTheta(theta.map((x, i) => (i === k ? v : x)))} />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <Button onClick={() => pendingInput && void run.run(pendingInput)} disabled={!pendingInput} busy={run.loading}>
                {source === "preset" ? "Load preset" : source === "simulate" ? "Simulate & run inference" : "Run inference on upload"}
              </Button>
            </div>
          </Card>

          {c && (
            <Card title="Committed model" subtitle="The data and parameters behind every result on this page.">
              <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-sm">
                <dt className="text-muted">Source</dt>
                <dd>{c.input.kind === "upload" ? `upload: ${c.input.fileName}` : c.input.kind === "simulate" ? `simulated (seed ${c.input.seed})` : "preset"}</dd>
                <dt className="text-muted">π</dt>
                <dd className="font-mono">({fmtNum(1 - c.params.p_init1, 2)}, {fmtNum(c.params.p_init1, 2)})</dd>
                <dt className="text-muted">Transitions</dt>
                <dd className="font-mono">{c.covariate && c.input.kind === "upload" && c.input.theta ? "covariate-driven" : `${fmtNum(c.params.switch01, 2)}, ${fmtNum(c.params.switch10, 2)}`}</dd>
                <dt className="text-muted">P(Y=1|S)</dt>
                <dd className="font-mono">({fmtNum(c.params.emit1_s0, 2)}, {fmtNum(c.params.emit1_s1, 2)})</dd>
                <dt className="text-muted">T</dt>
                <dd className="font-mono">{c.inf.T}</dd>
              </dl>
            </Card>
          )}
        </div>

        {/* --------------------------------------------------------- results */}
        <div className="flex min-w-0 flex-col gap-4">
          {run.error && <ErrorPanel error={run.error} onRetry={run.retry} />}
          {!c && run.loading && <Loading label="Running inference…" />}
          {c && inf && (
            <>
              <StaleNotice show={stale} />
              {run.loading && <Loading label="Computing the new run; the results below are from the previous run." />}

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <Stat label="log P(y₁:T)" value={fmtLog(inf.loglik)} note={inf.possible ? "Forward = Backward" : "impossible sequence"} />
                <Stat label="Backward log lik." value={fmtLog(inf.backward.loglik)} />
                <Stat label="Viterbi best log score" value={fmtLog(inf.viterbi.best_score)} />
                <Stat label="Selected node" value={`t=${sel.t}, S=${sel.state}`} />
              </div>

              {!inf.possible && (
                <Callout tone="warn" title="This sequence has probability zero under the model">
                  Filtering is undefined from the first impossible time on, smoothing is undefined everywhere, and there is no decoded path. These are mathematical zeros
                  (log 0 = −∞), not numerical underflow.
                </Callout>
              )}

              <Card
                title="Trellis"
                subtitle={inf.T > WINDOW ? `Showing times ${windowStart}–${Math.min(inf.T, windowStart + WINDOW - 1)} of ${inf.T}.` : "Rows are hidden states; columns are times."}
                actions={<Segmented label="Algorithm view" value={view} onChange={(v) => { setView(v); setStep(null); }} options={VIEWS} />}
              >
                <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
                  <StateTag k={0} /> <StateTag k={1} />
                  {c.states && (
                    <label className="ml-auto inline-flex items-center gap-2">
                      <input type="checkbox" checked={reveal} onChange={(e) => setReveal(e.target.checked)} />
                      Reveal {c.statesLabel?.toLowerCase()}
                    </label>
                  )}
                </div>
                {inf.T > WINDOW && (
                  <label className="mb-3 flex items-center gap-3 text-sm">
                    Window start
                    <input
                      type="range"
                      min={1}
                      max={inf.T - WINDOW + 1}
                      value={windowStart}
                      onChange={(e) => {
                        const w = Number(e.target.value);
                        setWindowStart(w);
                        setSel((s) => ({ ...s, t: Math.min(Math.max(s.t, w), w + WINDOW - 1) }));
                      }}
                      className="w-64"
                    />
                    <span className="font-mono">{windowStart}</span>
                  </label>
                )}
                <Trellis inf={inf} view={view} sel={sel} onSelect={select} windowStart={windowStart} obs={c.obs} truth={truthShown ? c.states : null} step={step} traceback={traceback} />
                <StepControls view={view} T={inf.T} step={step} setStep={(s) => { setStep(s); if (s !== null) select({ t: s, state: sel.state }); }} traceback={traceback} setTraceback={(r) => { setTraceback(r); if (r !== null && inf.viterbi.path) select({ t: r, state: inf.viterbi.path[r - 1] }); }} hasPath={inf.viterbi.path !== null} />
                {truthShown && <p className="mt-2 text-xs text-muted">Dashed boxes below the trellis are {c.statesLabel?.toLowerCase()}; they are never used by the algorithms.</p>}
              </Card>

              <Card title={`Worked recurrence: ${VIEWS.find((v) => v.value === view)?.label}, t = ${sel.t}, state ${sel.state}`} subtitle="Every number is read from the algorithm's own trace.">
                <Recurrence inf={inf} view={view} sel={sel} obs={c.obs} />
              </Card>

              <div className="grid gap-4 2xl:grid-cols-2">
                <Card title={`P(S_t = ${sel.state}): filtering vs smoothing`} subtitle="Click a point to select that time.">
                  <ProbPlot inf={inf} sel={sel} onSelect={select} truth={truthShown ? c.states : null} />
                </Card>
                <Card title={scoreTitle(view)} subtitle="Gaps mark −∞ (zero probability).">
                  <ScorePlot inf={inf} view={view} sel={sel} onSelect={select} />
                </Card>
              </div>

              <Card title="Values table" subtitle="A text equivalent of the trellis. Click a cell to select it.">
                <ValuesTable inf={inf} view={view} sel={sel} onSelect={select} obs={c.obs} truth={truthShown ? c.states : null} windowStart={windowStart} />
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function scoreTitle(view: View) {
  if (view === "forward") return "Forward: log P(y₁:t, Sₜ = j) and log P(y₁:t)";
  if (view === "backward") return "Backward: log suffix likelihood log P(yₜ₊₁:T | Sₜ = j)";
  if (view === "viterbi") return "Viterbi: log best-prefix score δₜ(j)";
  return "Smoothing: log P(y₁:T, Sₜ = j)";
}

function StepControls({ view, T, step, setStep, traceback, setTraceback, hasPath }: {
  view: View;
  T: number;
  step: number | null;
  setStep: (s: number | null) => void;
  traceback: number | null;
  setTraceback: (r: number | null) => void;
  hasPath: boolean;
}) {
  if (view === "smoothing") return null;
  const reverse = view === "backward";
  const done = step === null || (reverse ? step <= 1 : step >= T);
  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 text-sm">
      <span className="text-muted">{reverse ? "Reverse stepping (t = T → 1):" : "Stepping (t = 1 → T):"}</span>
      <Button variant="secondary" onClick={() => setStep(reverse ? T : 1)}>
        {step === null ? "Start" : "Restart"}
      </Button>
      <Button variant="secondary" disabled={done} onClick={() => step !== null && setStep(reverse ? step - 1 : step + 1)}>
        {reverse ? "← Compute t − 1" : "Compute t + 1 →"}
      </Button>
      <Button variant="ghost" disabled={step === null} onClick={() => setStep(null)}>
        Show all
      </Button>
      {step !== null && <span className="font-mono text-xs text-muted">computed through t = {step}</span>}
      {view === "viterbi" && hasPath && (
        <span className="ml-auto flex flex-wrap items-center gap-2">
          <span className="text-muted">Traceback:</span>
          <Button variant="secondary" onClick={() => setTraceback(T)}>
            {traceback === null ? "Start at t = T" : "Restart"}
          </Button>
          <Button variant="secondary" disabled={traceback === null || traceback <= 1} onClick={() => traceback !== null && setTraceback(traceback - 1)}>
            Follow pointer ←
          </Button>
          <Button variant="ghost" disabled={traceback === null} onClick={() => setTraceback(null)}>
            Full path
          </Button>
        </span>
      )}
    </div>
  );
}

function selMarker(x: number, y: number | null): PlotData {
  return {
    x: [x],
    y: [y],
    mode: "markers",
    name: "selected",
    showlegend: false,
    hoverinfo: "skip",
    marker: { size: 16, color: "rgba(0,0,0,0)", line: { color: "#14213d", width: 2.5 } },
  } as PlotData;
}

function ProbPlot({ inf, sel, onSelect, truth }: { inf: InferenceResponse; sel: Selection; onSelect: (s: Selection) => void; truth: number[] | null }) {
  const k = sel.state;
  const ts = range(inf.T);
  const filt = inf.forward.filtered.map((r, i) => (inf.forward.filtered_defined[i] ? r[k] : null));
  const smooth = inf.smoothing.defined ? col(inf.smoothing.smoothed, k) : ts.map(() => null);
  const data: PlotData[] = [
    { x: ts, y: filt, name: `filtered P(Sₜ=${k} | y₁:ₜ)`, mode: "lines+markers", connectgaps: false, line: { color: STATE_COLOR[k], width: 2, dash: "dot" }, marker: { symbol: `${STATE_SYMBOL[k]}-open`, size: 8, color: STATE_COLOR[k] } } as PlotData,
    { x: ts, y: smooth, name: `smoothed P(Sₜ=${k} | y₁:T)`, mode: "lines+markers", connectgaps: false, line: { color: STATE_COLOR[k], width: 2.5 }, marker: { symbol: STATE_SYMBOL[k], size: 8, color: STATE_COLOR[k] } } as PlotData,
  ];
  if (truth) data.push({ x: ts, y: truth.map((s) => (s === k ? 1 : 0)), name: `truth: Sₜ = ${k} (1/0)`, mode: "markers", marker: { symbol: "x-thin", size: 9, color: TRUTH_COLOR, line: { width: 2, color: TRUTH_COLOR } } } as PlotData);
  data.push(selMarker(sel.t, inf.smoothing.defined ? inf.smoothing.smoothed[sel.t - 1][k] : filt[sel.t - 1]));
  const layout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: "time t" }, dtick: inf.T <= 30 ? 1 : undefined }, yaxis: { title: { text: "probability" }, range: [-0.04, 1.04] } }), [inf.T]);
  return <Plot data={data} layout={layout} height={300} ariaLabel={`Filtering and smoothing probabilities for state ${k}`} onClickPoint={(p) => onSelect({ t: p.x, state: k })} />;
}

function ScorePlot({ inf, view, sel, onSelect }: { inf: InferenceResponse; view: View; sel: Selection; onSelect: (s: Selection) => void }) {
  const ts = range(inf.T);
  const rows = view === "forward" ? inf.forward.log_alpha : view === "backward" ? inf.backward.log_beta : view === "viterbi" ? inf.viterbi.log_delta : inf.smoothing.log_joint;
  const sym = view === "forward" ? "a" : view === "backward" ? "b" : view === "viterbi" ? "δ" : "a+b";
  const data: PlotData[] = [0, 1].map(
    (k) =>
      ({
        x: ts,
        y: col(rows, k),
        name: `${sym}ₜ(${k}), state ${k}`,
        mode: "lines+markers",
        connectgaps: false,
        line: { color: STATE_COLOR[k], width: 2, dash: STATE_DASH[k] },
        marker: { symbol: STATE_SYMBOL[k], size: 8, color: STATE_COLOR[k] },
      }) as PlotData,
  );
  if (view === "forward") data.push({ x: ts, y: inf.forward.log_norm, name: "log P(y₁:ₜ)", mode: "lines", connectgaps: false, line: { color: "#5b6478", width: 1.5, dash: "longdash" } } as PlotData);
  data.push(selMarker(sel.t, rows[sel.t - 1][sel.state]));
  const layout = useMemo<Partial<PlotLayout>>(() => ({ xaxis: { title: { text: "time t" }, dtick: inf.T <= 30 ? 1 : undefined }, yaxis: { title: { text: "natural log" } } }), [inf.T]);
  return <Plot data={data} layout={layout} height={300} ariaLabel={`${view} log scores over time`} onClickPoint={(p) => p.curveNumber < 2 && onSelect({ t: p.x, state: p.curveNumber })} />;
}

function ValuesTable({ inf, view, sel, onSelect, obs, truth, windowStart }: {
  inf: InferenceResponse;
  view: View;
  sel: Selection;
  onSelect: (s: Selection) => void;
  obs: number[];
  truth: number[] | null;
  windowStart: number;
}) {
  const t1 = Math.min(inf.T, windowStart + WINDOW - 1);
  const times = range(t1 - windowStart + 1, windowStart);
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">{view} values by time and state</caption>
        <thead>
          <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-muted">
            <th scope="col" className="px-2 py-1.5">t</th>
            <th scope="col" className="px-2 py-1.5">yₜ</th>
            {truth && <th scope="col" className="px-2 py-1.5">truth</th>}
            {[0, 1].map((k) => (
              <th key={k} scope="col" className="px-2 py-1.5"><StateTag k={k} /></th>
            ))}
            <th scope="col" className="px-2 py-1.5">filtered P(S=1)</th>
            <th scope="col" className="px-2 py-1.5">smoothed P(S=1)</th>
            {view === "viterbi" && <th scope="col" className="px-2 py-1.5">decoded</th>}
          </tr>
        </thead>
        <tbody>
          {times.map((t) => (
            <tr key={t} className={`border-b border-line/60 ${sel.t === t ? "bg-paper" : ""}`}>
              <th scope="row" className="px-2 py-1 text-left font-mono font-normal">{t}</th>
              <td className="px-2 py-1 font-mono">{obs[t - 1]}</td>
              {truth && <td className="px-2 py-1 font-mono">{truth[t - 1]}</td>}
              {[0, 1].map((k) => {
                const v = nodeValue(inf, view, t, k);
                const active = sel.t === t && sel.state === k;
                return (
                  <td key={k} className="px-1 py-0.5">
                    <button
                      type="button"
                      aria-pressed={active}
                      aria-label={`Select time ${t}, state ${k}`}
                      onClick={() => onSelect({ t, state: k })}
                      className={`w-full rounded px-1.5 py-0.5 text-left font-mono tabular-nums ${active ? "bg-navy text-white" : "hover:bg-paper"}`}
                    >
                      {v.text}
                    </button>
                  </td>
                );
              })}
              <td className="px-2 py-1 font-mono">{inf.forward.filtered_defined[t - 1] ? fmtNum(inf.forward.filtered[t - 1][1], 4) : "undefined"}</td>
              <td className="px-2 py-1 font-mono">{inf.smoothing.defined ? fmtNum(inf.smoothing.smoothed[t - 1][1], 4) : "undefined"}</td>
              {view === "viterbi" && <td className="px-2 py-1 font-mono">{inf.viterbi.path ? inf.viterbi.path[t - 1] : "—"}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
