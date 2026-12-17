import { useEffect, useMemo, useRef } from "react";
import { Handle, MarkerType, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import type { InferenceResponse, Num } from "../types/api";
import { STATE_COLOR, STATE_GLYPH, STATE_SOFT } from "../lib/colors";
import { fmtLog, fmtNum } from "../lib/format";
import { isComputed, moveSelection, tracebackVisible, WINDOW, type Selection, type View } from "../lib/selection";

const DX = 118;
const DY = 96;
const TOP = 56;
const NODE_W = 92;

type StateNodeData = {
  t: number;
  k: number;
  value: string;
  sub: string;
  selected: boolean;
  computed: boolean;
  impossible: boolean;
  onPath: boolean;
};
type RowNodeData = { text: string; tone: "obs" | "truth" | "head"; k?: number };

function StateNode({ data }: NodeProps<Node<StateNodeData>>) {
  const d = data;
  const color = STATE_COLOR[d.k];
  return (
    <div
      className="relative flex flex-col items-center justify-center rounded-lg border-2 text-center"
      style={{
        width: NODE_W,
        height: 56,
        borderColor: d.selected ? "#14213d" : d.onPath ? color : "#c9d0dc",
        background: !d.computed ? "#f3f4f7" : d.impossible ? "repeating-linear-gradient(135deg,#fff,#fff 5px,#eef0f4 5px,#eef0f4 10px)" : STATE_SOFT[d.k],
        boxShadow: d.selected ? "0 0 0 3px rgba(29,78,137,0.25)" : undefined,
        opacity: d.computed ? 1 : 0.55,
        cursor: "pointer",
      }}
    >
      <Handle type="target" position={Position.Left} style={{ opacity: 0, pointerEvents: "none" }} />
      <span className="absolute left-1.5 top-0.5 text-[10px] font-semibold" style={{ color }} aria-hidden>
        {STATE_GLYPH[d.k]}
      </span>
      <span className="font-mono text-[13px] font-medium tabular-nums text-navy">{d.computed ? d.value : "···"}</span>
      <span className="font-mono text-[10px] text-muted">{d.computed ? d.sub : "not yet"}</span>
      <Handle type="source" position={Position.Right} style={{ opacity: 0, pointerEvents: "none" }} />
    </div>
  );
}

function RowNode({ data }: NodeProps<Node<RowNodeData>>) {
  const d = data;
  if (d.tone === "head") return <div className="w-[92px] text-center text-xs font-semibold text-muted">{d.text}</div>;
  if (d.tone === "truth")
    return (
      <div className="flex w-[92px] items-center justify-center gap-1 rounded border border-dashed border-ink/40 bg-white px-1 py-0.5 text-xs text-ink">
        <span aria-hidden style={{ color: STATE_COLOR[d.k ?? 0] }}>
          {STATE_GLYPH[d.k ?? 0]}
        </span>
        {d.text}
      </div>
    );
  return <div className="w-[92px] rounded bg-navy px-1 py-0.5 text-center font-mono text-xs text-white">{d.text}</div>;
}

const nodeTypes = { state: StateNode, row: RowNode };

export function nodeValue(inf: InferenceResponse, view: View, t: number, k: number): { main: Num; text: string; sub: string } {
  const i = t - 1;
  if (view === "forward") {
    const v = inf.forward.log_alpha[i][k];
    const f = inf.forward.filtered_defined[i] ? inf.forward.filtered[i][k] : null;
    return { main: v, text: fmtLog(v, 3), sub: f === null ? "filt. undef." : `filt ${fmtNum(f, 3)}` };
  }
  if (view === "backward") {
    const v = inf.backward.log_beta[i][k];
    return { main: v, text: fmtLog(v, 3), sub: "b" };
  }
  if (view === "smoothing") {
    const v = inf.smoothing.defined ? inf.smoothing.smoothed[i][k] : null;
    return { main: v, text: v === null ? "undef." : fmtNum(v, 3), sub: "P(S|y₁:T)" };
  }
  const v = inf.viterbi.log_delta[i][k];
  const p = inf.viterbi.pointers[i][k];
  return { main: v, text: fmtLog(v, 3), sub: t === 1 ? "init" : p < 0 ? "no pointer" : `from ${p}` };
}

export function Trellis({
  inf,
  view,
  sel,
  onSelect,
  windowStart,
  obs,
  truth,
  step,
  traceback,
}: {
  inf: InferenceResponse;
  view: View;
  sel: Selection;
  onSelect: (s: Selection) => void;
  windowStart: number;
  obs: number[];
  truth: number[] | null;
  step: number | null;
  traceback: number | null;
}) {
  const T = inf.T;
  const K = inf.K;
  const t0 = windowStart;
  const t1 = Math.min(T, windowStart + WINDOW - 1);
  const path = inf.viterbi.path;

  const { nodes, edges } = useMemo(() => {
    const nodes: Node[] = [];
    const edges: Edge[] = [];
    for (let t = t0; t <= t1; t++) {
      const x = (t - t0) * DX;
      nodes.push({ id: `h-${t}`, type: "row", position: { x, y: 0 }, data: { text: `t = ${t}`, tone: "head" }, selectable: false, draggable: false });
      nodes.push({ id: `y-${t}`, type: "row", position: { x, y: 22 }, data: { text: `y = ${obs[t - 1]}`, tone: "obs" }, selectable: false, draggable: false });
      for (let k = 0; k < K; k++) {
        const v = nodeValue(inf, view, t, k);
        const onPath = view === "viterbi" && path !== null && path[t - 1] === k && tracebackVisible(t, traceback);
        nodes.push({
          id: `n-${t}-${k}`,
          type: "state",
          position: { x, y: TOP + k * DY },
          data: {
            t,
            k,
            value: v.text,
            sub: v.sub,
            selected: sel.t === t && sel.state === k,
            computed: isComputed(view, t, step, T),
            impossible: v.main === null,
            onPath,
          } satisfies StateNodeData,
          draggable: false,
          ariaLabel: `Time ${t}, state ${k}: ${v.text}`,
        });
      }
      if (truth) {
        const s = truth[t - 1];
        nodes.push({
          id: `s-${t}`,
          type: "row",
          position: { x, y: TOP + K * DY - 18 },
          data: { text: `truth ${s}`, tone: "truth", k: s },
          selectable: false,
          draggable: false,
        });
      }
    }
    for (let t = t0; t < t1; t++) {
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) {
          let stroke = "#cfd5e0";
          let width = 1;
          let dash: string | undefined;
          let label: string | undefined;
          let z = 0;
          const into = sel.t === t + 1 && sel.state === j;
          const outOf = sel.t === t && sel.state === i;
          if (view === "forward" && into && isComputed(view, t + 1, step, T)) {
            stroke = "#14213d";
            width = 2.2;
            label = fmtLog(inf.forward.candidates[t][i][j], 2);
            z = 2;
          } else if (view === "backward" && outOf && isComputed(view, t, step, T)) {
            stroke = "#14213d";
            width = 2.2;
            label = fmtLog(inf.backward.terms[t - 1][i][j], 2);
            z = 2;
          } else if (view === "viterbi" && into && isComputed(view, t + 1, step, T)) {
            const win = inf.viterbi.pointers[t][j] === i;
            stroke = win ? "#14213d" : "#8a93a6";
            width = win ? 2.6 : 1.4;
            dash = win ? undefined : "5 4";
            label = `${fmtLog(inf.viterbi.candidates[t][i][j], 2)}${win ? " ✓" : ""}`;
            z = 2;
          }
          if (view === "viterbi" && path && path[t - 1] === i && path[t] === j && tracebackVisible(t, traceback) && z === 0) {
            stroke = STATE_COLOR[j];
            width = 3;
            z = 1;
          }
          edges.push({
            id: `e-${t}-${i}-${j}`,
            source: `n-${t}-${i}`,
            target: `n-${t + 1}-${j}`,
            style: { stroke, strokeWidth: width, strokeDasharray: dash },
            markerEnd: z > 0 ? { type: MarkerType.ArrowClosed, color: stroke, width: 14, height: 14 } : undefined,
            label,
            labelStyle: { fontFamily: "JetBrains Mono, monospace", fontSize: 10, fill: "#14213d" },
            labelBgStyle: { fill: "#ffffff" },
            labelBgPadding: [3, 2] as [number, number],
            zIndex: z,
            focusable: false,
            selectable: false,
          });
        }
      }
    }
    return { nodes, edges };
  }, [inf, view, sel, t0, t1, obs, truth, step, traceback, path, K, T]);

  // Keep the selected column visible when the trellis is wider than its container.
  const scroller = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const x = 20 + (sel.t - t0) * DX;
    if (x < el.scrollLeft + 10 || x + NODE_W > el.scrollLeft + el.clientWidth - 10) {
      el.scrollTo({ left: Math.max(0, x - el.clientWidth / 2 + NODE_W / 2), behavior: "smooth" });
    }
  }, [sel.t, t0]);

  const height = TOP + K * DY + (truth ? 24 : 0) + 12;
  const width = (t1 - t0) * DX + NODE_W + 40;

  return (
    <div
      ref={scroller}
      tabIndex={0}
      role="grid"
      aria-label={`Trellis, times ${t0} to ${t1}. Selected time ${sel.t}, state ${sel.state}. Use arrow keys to move the selection.`}
      onKeyDown={(e) => {
        const next = moveSelection(sel, e.key, T, K);
        if (next) {
          e.preventDefault();
          onSelect(next);
        }
      }}
      className="overflow-x-auto rounded-lg border border-line bg-white"
    >
      <div style={{ width: Math.max(width, 320), height }}>
        <ReactFlow
          key={`${t0}-${t1}-${T}`}
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          defaultViewport={{ x: 20, y: 8, zoom: 1 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          nodesFocusable={false}
          edgesFocusable={false}
          panOnDrag={false}
          zoomOnScroll={false}
          zoomOnPinch={false}
          zoomOnDoubleClick={false}
          panOnScroll={false}
          preventScrolling={false}
          onNodeClick={(_, n) => {
            if (n.type === "state") {
              const d = n.data as StateNodeData;
              onSelect({ t: d.t, state: d.k });
            }
          }}
          proOptions={{ hideAttribution: false }}
        />
      </div>
    </div>
  );
}
