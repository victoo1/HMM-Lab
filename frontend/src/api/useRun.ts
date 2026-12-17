// Run lifecycle: only the latest run may update result, error or loading state.
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, newRequestId } from "./client";

export interface RunState<T, I> {
  result: T | null; // last successful result (kept visible while a new run loads)
  resultInputs: I | null; // inputs that produced `result`
  error: ApiError | null;
  errorInputs: I | null; // inputs of the failed run, for retry
  loading: boolean;
  requestId: string | null;
}

export function useRun<T, I>(fn: (inputs: I, requestId: string, signal: AbortSignal) => Promise<T>) {
  const [state, setState] = useState<RunState<T, I>>({
    result: null,
    resultInputs: null,
    error: null,
    errorInputs: null,
    loading: false,
    requestId: null,
  });
  const latest = useRef<string | null>(null);
  const ctrl = useRef<AbortController | null>(null);

  // On unmount (e.g. a keyed card replaced after a new fit), abort the pending request
  // and drop its result so nothing computed for the old inputs can arrive later.
  useEffect(
    () => () => {
      latest.current = null;
      ctrl.current?.abort();
    },
    [],
  );

  const run = useCallback(
    async (inputs: I) => {
      const rid = newRequestId();
      latest.current = rid;
      ctrl.current?.abort(); // the browser stops waiting; the server may still finish the old run
      const c = new AbortController();
      ctrl.current = c;
      setState((s) => ({ ...s, loading: true, error: null, requestId: rid }));
      try {
        const res = await fn(inputs, rid, c.signal);
        if (latest.current !== rid) return; // stale success
        setState({ result: res, resultInputs: inputs, error: null, errorInputs: null, loading: false, requestId: rid });
      } catch (err) {
        if (latest.current !== rid) return; // stale error
        if ((err as Error).name === "AbortError") return;
        const e = err instanceof ApiError ? err : new ApiError(0, "client_error", String(err), [], rid);
        setState((s) => ({ ...s, error: e, errorInputs: inputs, loading: false }));
      }
    },
    [fn],
  );

  const retry = useCallback(() => {
    if (state.errorInputs !== null) void run(state.errorInputs);
  }, [run, state.errorInputs]);

  return { ...state, run, retry };
}
