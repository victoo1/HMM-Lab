import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ApiError } from "./client";
import { useRun } from "./useRun";

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe("useRun request lifecycle", () => {
  it("ignores an older success that arrives after a newer one", async () => {
    const pending: Record<string, ReturnType<typeof deferred<string>>> = {};
    const { result } = renderHook(() =>
      useRun((input: string) => {
        pending[input] = deferred<string>();
        return pending[input].promise;
      }),
    );
    act(() => void result.current.run("old"));
    act(() => void result.current.run("new"));
    await act(async () => pending.new.resolve("NEW"));
    expect(result.current.result).toBe("NEW");
    await act(async () => pending.old.resolve("OLD"));
    expect(result.current.result).toBe("NEW");
    expect(result.current.resultInputs).toBe("new");
    expect(result.current.loading).toBe(false);
  });

  it("ignores a stale error and keeps the previous result while loading", async () => {
    const pending: Record<string, ReturnType<typeof deferred<string>>> = {};
    const { result } = renderHook(() =>
      useRun((input: string) => {
        pending[input] = deferred<string>();
        return pending[input].promise;
      }),
    );
    act(() => void result.current.run("a"));
    await act(async () => pending.a.resolve("A"));
    act(() => void result.current.run("b"));
    expect(result.current.loading).toBe(true);
    expect(result.current.result).toBe("A"); // previous result stays visible
    act(() => void result.current.run("c"));
    await act(async () => pending.b.reject(new ApiError(500, "internal_error", "boom", [], "rb")));
    expect(result.current.error).toBeNull();
    await act(async () => pending.c.resolve("C"));
    expect(result.current.result).toBe("C");
  });

  it("reports the latest error and retries with the same inputs", async () => {
    const calls: string[] = [];
    let fail = true;
    const { result } = renderHook(() =>
      useRun(async (input: string) => {
        calls.push(input);
        if (fail) throw new ApiError(422, "validation_error", "bad", [{ loc: ["body", "T"], msg: "too big" }], "r1");
        return `ok:${input}`;
      }),
    );
    await act(async () => result.current.run("x"));
    expect(result.current.error?.code).toBe("validation_error");
    expect(result.current.errorInputs).toBe("x");
    fail = false;
    await act(async () => result.current.retry());
    await waitFor(() => expect(result.current.result).toBe("ok:x"));
    expect(calls).toEqual(["x", "x"]);
    expect(result.current.error).toBeNull();
  });
});
