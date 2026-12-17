import { useId, type ReactNode } from "react";
import type { ApiError } from "../api/client";
import { STATE_COLOR, STATE_GLYPH } from "../lib/colors";

export function Card({ title, subtitle, children, actions, className = "" }: {
  title?: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  actions?: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-xl border border-line bg-white shadow-[0_1px_2px_rgba(20,33,61,0.04)] ${className}`}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-5 py-3">
          <div>
            {title && <h3 className="font-semibold text-navy">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-sm text-muted">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      <div className="px-5 py-4">{children}</div>
    </section>
  );
}

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children: ReactNode }) {
  return (
    <div className="mb-6 max-w-4xl">
      <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent">{eyebrow}</p>
      <h2 className="mt-1 font-serif text-3xl font-semibold text-navy">{title}</h2>
      <div className="mt-2 text-[15px] leading-relaxed text-muted">{children}</div>
    </div>
  );
}

export function Hint({ text }: { text: string }) {
  return (
    <span className="group relative ml-1 inline-flex align-middle">
      <span
        tabIndex={0}
        aria-label={text}
        className="inline-flex h-4 w-4 cursor-help items-center justify-center rounded-full border border-muted/50 text-[10px] font-semibold text-muted"
      >
        ?
      </span>
      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-30 mb-2 w-60 -translate-x-1/2 rounded-md bg-navy px-3 py-2 text-xs font-normal leading-snug text-white opacity-0 shadow-lg transition-opacity group-focus-within:opacity-100 group-hover:opacity-100"
      >
        {text}
      </span>
    </span>
  );
}

export function NumberField({ label, value, onChange, min, max, step = 0.01, hint, integer = false, suffix }: {
  label: ReactNode;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step?: number;
  hint?: string;
  integer?: boolean;
  suffix?: ReactNode;
}) {
  const id = useId();
  const invalid = !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value));
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-sm font-medium text-ink">
        {label}
        {hint && <Hint text={hint} />}
      </label>
      <div className="flex items-center gap-2">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          value={Number.isFinite(value) ? value : ""}
          min={min}
          max={max}
          step={step}
          aria-invalid={invalid}
          onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))}
          className={`w-full rounded-md border px-2.5 py-1.5 font-mono text-sm tabular-nums ${invalid ? "border-red-500 bg-red-50" : "border-line bg-white"}`}
        />
        {suffix && <span className="shrink-0 text-xs text-muted">{suffix}</span>}
      </div>
      {invalid && <span className="text-xs text-red-700">Enter {integer ? "an integer" : "a value"} in [{min}, {max}].</span>}
    </div>
  );
}

export function Select<T extends string | number>({ label, value, options, onChange, hint }: {
  label: ReactNode;
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
  hint?: string;
}) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-sm font-medium text-ink">
        {label}
        {hint && <Hint text={hint} />}
      </label>
      <select
        id={id}
        value={String(value)}
        onChange={(e) => {
          const opt = options.find((o) => String(o.value) === e.target.value);
          if (opt) onChange(opt.value);
        }}
        className="rounded-md border border-line bg-white px-2.5 py-1.5 text-sm"
      >
        {options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

export function Segmented<T extends string>({ label, value, options, onChange }: {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex flex-wrap rounded-lg border border-line bg-paper p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
            value === o.value ? "bg-white text-navy shadow-sm ring-1 ring-line" : "text-muted hover:text-navy"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Button({ children, onClick, variant = "primary", disabled, type = "button", busy }: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "primary" | "secondary" | "ghost";
  disabled?: boolean;
  type?: "button" | "submit";
  busy?: boolean;
}) {
  const styles = {
    primary: "bg-navy text-white hover:bg-accent disabled:bg-navy/40",
    secondary: "border border-line bg-white text-navy hover:bg-paper disabled:text-muted",
    ghost: "text-accent hover:bg-paper",
  }[variant];
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled || busy}
      aria-busy={busy}
      className={`inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm font-semibold transition-colors disabled:cursor-not-allowed ${styles}`}
    >
      {busy && <Spinner />}
      {children}
    </button>
  );
}

export function Spinner() {
  return <span aria-hidden className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />;
}

export function Callout({ tone = "info", title, children }: { tone?: "info" | "warn" | "error" | "ok"; title?: ReactNode; children: ReactNode }) {
  const t = {
    info: ["border-sky-200 bg-sky-50", "i", "text-sky-900"],
    warn: ["border-amber-300 bg-amber-50", "!", "text-amber-900"],
    error: ["border-red-300 bg-red-50", "×", "text-red-900"],
    ok: ["border-emerald-300 bg-emerald-50", "✓", "text-emerald-900"],
  }[tone];
  return (
    <div role={tone === "error" ? "alert" : "note"} className={`flex gap-3 rounded-lg border px-4 py-3 text-sm ${t[0]} ${t[2]}`}>
      <span aria-hidden className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-white/70 text-xs font-bold">
        {t[1]}
      </span>
      <div className="leading-relaxed">
        {title && <p className="font-semibold">{title}</p>}
        {children}
      </div>
    </div>
  );
}

export function ErrorPanel({ error, onRetry }: { error: ApiError; onRetry?: () => void }) {
  return (
    <Callout tone="error" title={`Request failed (${error.code})`}>
      <p>{error.message}</p>
      {error.fields.length > 0 && (
        <ul className="mt-1 list-disc pl-5">
          {error.fields.slice(0, 5).map((f, i) => (
            <li key={i}>
              <code>{f.loc.filter((l) => l !== "body").join(".")}</code>: {f.msg}
            </li>
          ))}
        </ul>
      )}
      <p className="mt-1 text-xs opacity-75">Request ID: {error.requestId}</p>
      {onRetry && (
        <div className="mt-2">
          <Button variant="secondary" onClick={onRetry}>
            Retry with the same inputs
          </Button>
        </div>
      )}
    </Callout>
  );
}

export function Loading({ label }: { label: string }) {
  return (
    <div role="status" aria-live="polite" className="flex items-center gap-2 text-sm text-muted">
      <Spinner /> {label}
    </div>
  );
}

export function StateTag({ k, label }: { k: number; label?: string }) {
  return (
    <span className="inline-flex items-center gap-1 whitespace-nowrap font-medium">
      <span aria-hidden style={{ color: STATE_COLOR[k] }}>
        {STATE_GLYPH[k]}
      </span>
      {label ?? `State ${k}`}
    </span>
  );
}

export function Stat({ label, value, note }: { label: ReactNode; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-paper/60 px-3 py-2">
      <div className="text-xs font-medium text-muted">{label}</div>
      <div className="mt-0.5 font-mono text-lg tabular-nums text-navy">{value}</div>
      {note && <div className="text-xs text-muted">{note}</div>}
    </div>
  );
}

export function StaleNotice({ show, children }: { show: boolean; children?: ReactNode }) {
  if (!show) return null;
  return (
    <Callout tone="warn" title="Inputs changed">
      {children ?? "The results below still come from the previous run. Press the run button to apply your changes."}
    </Callout>
  );
}

export function Table({ head, rows, caption, className = "" }: { head: ReactNode[]; rows: ReactNode[][]; caption?: string; className?: string }) {
  return (
    <div className={`overflow-x-auto ${className}`}>
      <table className="w-full border-collapse text-sm">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-muted">
            {head.map((h, i) => (
              <th key={i} scope="col" className="px-2 py-1.5 font-semibold">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line/60 last:border-0">
              {r.map((c, j) => (
                <td key={j} className="px-2 py-1.5 font-mono tabular-nums">
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
