// Thin wrapper around plotly.js-dist-min (Plotly.react keeps zoom state across updates).
import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";


export type PlotData = Plotly.Data;
export type PlotLayout = Plotly.Layout;

export const AXIS = {
  gridcolor: "#e6e9f0",
  linecolor: "#9aa3b5",
  zeroline: false,
  tickfont: { color: "#5b6478", size: 11 },
  titlefont: { color: "#1f2a44", size: 12 },
};

export const BASE_LAYOUT: Partial<Plotly.Layout> = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#ffffff",
  font: { family: "Inter Variable, system-ui, sans-serif", color: "#1f2a44", size: 12 },
  margin: { t: 16, r: 16, b: 44, l: 56 },
  hovermode: "x unified",
  legend: { orientation: "h", y: 1.12, x: 0, font: { size: 11 } },
  hoverlabel: { bgcolor: "#ffffff", bordercolor: "#d9dee8", font: { color: "#1f2a44" } },
};

export function Plot({
  data,
  layout,
  height = 300,
  ariaLabel,
  onClickPoint,
}: {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  height?: number;
  ariaLabel: string;
  onClickPoint?: (p: { x: number; y: number; curveNumber: number; pointIndex: number }) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const clickRef = useRef(onClickPoint);
  clickRef.current = onClickPoint;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const merged: Partial<Plotly.Layout> = {
      ...BASE_LAYOUT,
      ...layout,
      height,
      xaxis: { ...AXIS, ...(layout?.xaxis ?? {}) },
      yaxis: { ...AXIS, ...(layout?.yaxis ?? {}) },
    };
    void Plotly.react(el, data, merged, { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] });
  }, [data, layout, height]);

  useEffect(() => {
    const el = ref.current as (HTMLDivElement & { on?: (ev: string, cb: (e: Plotly.PlotMouseEvent) => void) => void }) | null;
    if (!el || !el.on) return;
    el.on("plotly_click", (e) => {
      const p = e.points?.[0];
      if (p && clickRef.current) clickRef.current({ x: Number(p.x), y: Number(p.y), curveNumber: p.curveNumber, pointIndex: p.pointIndex });
    });
  }, []);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={ref} role="img" aria-label={ariaLabel} className="w-full" style={{ minHeight: height }} />;
}
