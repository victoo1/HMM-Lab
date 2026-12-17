import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { api } from "./api/endpoints";
import { Button, Loading } from "./components/ui";
import ModelInference from "./pages/ModelInference";

const Numerical = lazy(() => import("./pages/Numerical"));
const Learning = lazy(() => import("./pages/Learning"));
const Evaluation = lazy(() => import("./pages/Evaluation"));
const Application = lazy(() => import("./pages/Application"));

export const ROUTES = [
  { path: "/model", n: 1, label: "Model & Inference", short: "Inference" },
  { path: "/numerical", n: 2, label: "Numerical Computing", short: "Numerics" },
  { path: "/learning", n: 3, label: "Learning & Optimization", short: "Learning" },
  { path: "/evaluation", n: 4, label: "Statistical Evaluation", short: "Evaluation" },
  { path: "/application", n: 5, label: "Real-world Application", short: "Application" },
] as const;

function currentPath(): string {
  const p = window.location.pathname.replace(/\/+$/, "");
  return ROUTES.some((r) => r.path === p) ? p : "/model";
}

function HealthBanner() {
  const [state, setState] = useState<"checking" | "ok" | "down">("checking");
  const check = useCallback(() => {
    setState("checking");
    api
      .health()
      .then(() => setState("ok"))
      .catch(() => setState("down"));
  }, []);
  useEffect(check, [check]);
  if (state !== "down") return null;
  return (
    <div role="alert" className="border-b border-red-200 bg-red-50 px-6 py-2 text-sm text-red-900">
      <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-3">
        The computation server is not responding. Pages will show their last results, but new runs will fail.
        <Button variant="secondary" onClick={check}>
          Retry connection
        </Button>
      </div>
    </div>
  );
}

export default function App() {
  const [path, setPath] = useState(currentPath);

  useEffect(() => {
    if (window.location.pathname !== path) window.history.replaceState(null, "", path);
    const onPop = () => setPath(currentPath());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const go = (p: string) => {
    if (p === path) return;
    window.history.pushState(null, "", p);
    setPath(p);
    window.scrollTo({ top: 0 });
  };

  const route = ROUTES.find((r) => r.path === path)!;
  useEffect(() => {
    document.title = `${route.label} · HMM Lab`;
  }, [route]);

  return (
    <div className="min-h-full">
      <header className="sticky top-0 z-40 border-b border-line bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-x-8 gap-y-2 px-6 py-3">
          <a href="/model" onClick={(e) => { e.preventDefault(); go("/model"); }} className="flex items-center gap-2.5">
            <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden>
              <circle cx="9" cy="16" r="6" fill="#257de0" />
              <rect x="17" y="10" width="12" height="12" rx="2" fill="#f47230" />
            </svg>
            <span>
              <span className="block font-serif text-lg font-semibold leading-tight text-navy">HMM Lab</span>
              <span className="block text-[11px] leading-tight text-muted">Hidden Markov models, computed and explained</span>
            </span>
          </a>
          <nav aria-label="Labs" className="-mx-1 flex flex-1 gap-1 overflow-x-auto">
            {ROUTES.map((r) => {
              const active = r.path === path;
              return (
                <a
                  key={r.path}
                  href={r.path}
                  aria-current={active ? "page" : undefined}
                  onClick={(e) => { e.preventDefault(); go(r.path); }}
                  className={`flex shrink-0 items-center gap-2 rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${active ? "bg-navy text-white" : "text-ink hover:bg-paper"}`}
                >
                  <span className={`flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-bold ${active ? "bg-white text-navy" : "bg-paper text-muted"}`}>{r.n}</span>
                  <span className="hidden lg:inline">{r.label}</span>
                  <span className="lg:hidden">{r.short}</span>
                </a>
              );
            })}
          </nav>
        </div>
      </header>
      <HealthBanner />
      <main className="mx-auto max-w-[1500px] px-4 py-8 sm:px-6">
        <Suspense fallback={<Loading label="Loading lab…" />}>
          {path === "/model" && <ModelInference />}
          {path === "/numerical" && <Numerical />}
          {path === "/learning" && <Learning />}
          {path === "/evaluation" && <Evaluation />}
          {path === "/application" && <Application />}
        </Suspense>
      </main>
      <footer className="border-t border-line bg-white px-6 py-5 text-xs text-muted">
        <div className="mx-auto max-w-[1500px]">
          HMM Lab · BIOSTAT 615 final project · All computation runs in the project's own Python engine (NumPy/SciPy) behind a FastAPI service.
        </div>
      </footer>
    </div>
  );
}
