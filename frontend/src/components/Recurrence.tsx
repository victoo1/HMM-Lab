import type { InferenceResponse, Num } from "../types/api";
import { texLog, texNum } from "../lib/format";
import type { Selection, View } from "../lib/selection";
import { Tex } from "./Tex";

/** max(c) + log sum exp(c - max) with the actual numbers; null entries are -inf. */
export function lseTex(c: Num[]): { tex: string; value: Num } {
  const finite = c.filter((v): v is number => v !== null);
  if (finite.length === 0) return { tex: "-\\infty \\;(\\text{all terms are } -\\infty)", value: null };
  const m = Math.max(...finite);
  const s = finite.reduce((acc, v) => acc + Math.exp(v - m), 0);
  const parts = c.map((v) => (v === null ? "0" : `e^{${(v - m).toFixed(3)}}`)).join(" + ");
  const value = m + Math.log(s);
  return { tex: `${m.toFixed(3)} + \\log\\left(${parts}\\right) = ${value.toFixed(4)}`, value };
}

function Line({ children }: { children: string }) {
  return (
    <div className="overflow-x-auto py-0.5">
      <Tex block>{children}</Tex>
    </div>
  );
}

function Note({ children }: { children: React.ReactNode }) {
  return <p className="mt-2 text-sm leading-relaxed text-muted">{children}</p>;
}

export function Recurrence({ inf, view, sel, obs }: { inf: InferenceResponse; view: View; sel: Selection; obs: number[] }) {
  const { t, state: j } = sel;
  const T = inf.T;
  const K = inf.K;
  const i0 = t - 1;
  const e = inf.log_emit[i0][j];
  const ks = Array.from({ length: K }, (_, k) => k);
  const y = obs[i0];

  if (view === "forward") {
    const a = inf.forward.log_alpha[i0][j];
    if (t === 1) {
      return (
        <div>
          <Line>{`a_1(${j}) = \\log \\pi_{${j}} + e_1(${j})`}</Line>
          <Line>{`= ${texLog(inf.log_pi[j])} + \\log P(Y_1=${y}\\mid S_1=${j}) = ${texLog(inf.log_pi[j])} + (${texLog(e)}) = ${texLog(a, 4)}`}</Line>
          <Note>Initialization: the first time has no predecessor, so the Forward value is the log prior plus the log emission.</Note>
        </div>
      );
    }
    const cands = ks.map((i) => inf.forward.candidates[i0][i][j]);
    const l = lseTex(cands);
    return (
      <div>
        <Line>{`a_{${t}}(${j}) = e_{${t}}(${j}) + \\operatorname{LSE}_{i}\\big(a_{${t - 1}}(i) + \\log A_{${t - 1}}[i,${j}]\\big)`}</Line>
        {ks.map((i) => (
          <Line key={i}>{`c_{${i}} = a_{${t - 1}}(${i}) + \\log A_{${t - 1}}[${i},${j}] = ${texLog(inf.forward.log_alpha[i0 - 1][i])} + (${texLog(inf.log_A[i0 - 1][i][j])}) = ${texLog(cands[i])}`}</Line>
        ))}
        <Line>{`\\operatorname{LSE}(c) = ${l.tex}`}</Line>
        <Line>{`a_{${t}}(${j}) = ${texLog(e)} + (${texLog(l.value, 4)}) = ${texLog(inf.forward.log_alpha[i0][j], 4)}`}</Line>
        <Note>
          The incoming edges carry the candidates <Tex>{"c_i"}</Tex>. Log-sum-exp subtracts the largest candidate before exponentiating, so no
          term overflows or underflows. {t === T && "This is the last time: the log likelihood is LSE over the final column."}
        </Note>
        {t === T && <Line>{`\\log P(y_{1:${T}}) = \\operatorname{LSE}_j\\, a_{${T}}(j) = ${texLog(inf.loglik, 4)}`}</Line>}
      </div>
    );
  }

  if (view === "backward") {
    const b = inf.backward.log_beta[i0][j];
    if (t === T) {
      return (
        <div>
          <Line>{`b_{${T}}(${j}) = 0 = \\log 1`}</Line>
          <Note>Initialization at the last time: there are no future observations, so their conditional probability is 1. Backward then runs in reverse, from t = {T} down to 1.</Note>
        </div>
      );
    }
    const terms = ks.map((k) => inf.backward.terms[i0][j][k]);
    const l = lseTex(terms);
    return (
      <div>
        <Line>{`b_{${t}}(${j}) = \\operatorname{LSE}_{k}\\big(\\log A_{${t}}[${j},k] + e_{${t + 1}}(k) + b_{${t + 1}}(k)\\big)`}</Line>
        {ks.map((k) => (
          <Line key={k}>{`d_{${k}} = ${texLog(inf.log_A[i0][j][k])} + (${texLog(inf.log_emit[i0 + 1][k])}) + (${texLog(inf.backward.log_beta[i0 + 1][k])}) = ${texLog(terms[k])}`}</Line>
        ))}
        <Line>{`b_{${t}}(${j}) = ${l.tex}`}</Line>
        <Note>
          Outgoing edges carry the terms <Tex>{"d_k"}</Tex>: transition to state k, emit <Tex>{`y_{${t + 1}}=${obs[i0 + 1]}`}</Tex>, then
          explain the rest of the sequence. Value: <Tex>{`b_{${t}}(${j}) = \\log P(y_{${t + 1}:${T}} \\mid S_{${t}}=${j}) = ${texLog(b, 4)}`}</Tex>.
        </Note>
        {t === 1 && <Line>{`\\log P(y_{1:${T}}) = \\operatorname{LSE}_j\\big(\\log\\pi_j + e_1(j) + b_1(j)\\big) = ${texLog(inf.backward.loglik, 4)}`}</Line>}
      </div>
    );
  }

  if (view === "smoothing") {
    if (!inf.smoothing.defined) {
      return (
        <div>
          <Line>{`P(S_{${t}}=${j} \\mid y_{1:${T}}) = \\frac{P(y_{1:${T}}, S_{${t}}=${j})}{P(y_{1:${T}})} = \\frac{0}{0}`}</Line>
          <Note>The complete sequence is impossible under this model (its likelihood is exactly zero), so smoothed probabilities are undefined.</Note>
        </div>
      );
    }
    const joint = ks.map((k) => inf.smoothing.log_joint[i0][k]);
    const l = lseTex(joint);
    return (
      <div>
        <Line>{`\\gamma_{${t}}(${j}) = \\exp\\big(a_{${t}}(${j}) + b_{${t}}(${j}) - \\operatorname{LSE}_k[a_{${t}}(k) + b_{${t}}(k)]\\big)`}</Line>
        {ks.map((k) => (
          <Line key={k}>{`a_{${t}}(${k}) + b_{${t}}(${k}) = ${texLog(inf.forward.log_alpha[i0][k])} + (${texLog(inf.backward.log_beta[i0][k])}) = ${texLog(joint[k])}`}</Line>
        ))}
        <Line>{`\\operatorname{LSE} = ${l.tex}`}</Line>
        <Line>{`\\gamma_{${t}}(${j}) = \\exp(${texLog(joint[j], 4)} - (${texLog(l.value, 4)})) = ${texNum(inf.smoothing.smoothed[i0][j], 4)}`}</Line>
        <Note>
          The normalizer equals the log likelihood at every time ({texLog(inf.loglik, 4)}). Compare with filtering:{" "}
          <Tex>{`P(S_{${t}}=${j}\\mid y_{1:${t}}) = ${inf.forward.filtered_defined[i0] ? texNum(inf.forward.filtered[i0][j], 4) : "\\text{undefined}"}`}</Tex>, which ignores later observations.
        </Note>
      </div>
    );
  }

  // Viterbi
  const d = inf.viterbi.log_delta[i0][j];
  if (t === 1) {
    return (
      <div>
        <Line>{`\\delta_1(${j}) = \\log \\pi_{${j}} + e_1(${j}) = ${texLog(inf.log_pi[j])} + (${texLog(e)}) = ${texLog(d, 4)}`}</Line>
        <Note>Initialization: no predecessor pointer at t = 1.</Note>
      </div>
    );
  }
  const cands = ks.map((i) => inf.viterbi.candidates[i0][i][j]);
  const ptr = inf.viterbi.pointers[i0][j];
  return (
    <div>
      <Line>{`\\delta_{${t}}(${j}) = e_{${t}}(${j}) + \\max_i\\big(\\delta_{${t - 1}}(i) + \\log A_{${t - 1}}[i,${j}]\\big)`}</Line>
      {ks.map((i) => (
        <Line key={i}>{`m_{${i}} = ${texLog(inf.viterbi.log_delta[i0 - 1][i])} + (${texLog(inf.log_A[i0 - 1][i][j])}) = ${texLog(cands[i])}${ptr === i ? "\\quad\\checkmark" : ""}`}</Line>
      ))}
      {ptr >= 0 ? (
        <Line>{`\\psi_{${t}}(${j}) = ${ptr},\\qquad \\delta_{${t}}(${j}) = ${texLog(e)} + (${texLog(cands[ptr])}) = ${texLog(d, 4)}`}</Line>
      ) : (
        <Line>{`\\delta_{${t}}(${j}) = -\\infty \\quad (\\text{unreachable: no pointer})`}</Line>
      )}
      <Note>
        Viterbi replaces log-sum-exp with a maximum and stores the winning predecessor (lowest index on ties).
        {t === T && inf.viterbi.best_score !== null && ` Best path log score: max over the final column = ${texLog(inf.viterbi.best_score, 4)}.`}
      </Note>
    </div>
  );
}
