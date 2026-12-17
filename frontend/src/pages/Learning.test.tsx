// Regression tests for the Lab 3 likelihood slice (independent review finding, 2026-12-16):
// a new covariate fit must discard the previous fit's slice and any slice request still
// pending for it.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CovariateResponse, SliceResponse } from "../types/api";
import Learning from "./Learning";

vi.mock("../components/Plot", () => ({
  Plot: ({ ariaLabel }: { ariaLabel: string }) => <div role="img" aria-label={ariaLabel} />,
}));

const NAMES = ["alpha01", "beta01", "alpha10", "beta10"];

function covFit(seed: number, theta: number[], x: number[]): CovariateResponse {
  return {
    simulated: true,
    T: 100,
    separation: "high",
    seed,
    x,
    obs: x.map((_, t) => t % 2),
    true_states: null,
    truth: { alpha01: -1, beta01: 0.8, alpha10: -0.8, beta10: -0.6 },
    emission_y1: [0.15, 0.85],
    pi: [0.5, 0.5],
    names: NAMES,
    bounds: [-8, 8],
    fit: {
      status: "converged",
      theta,
      loglik: -60,
      best_start: 0,
      boundary: false,
      boundary_params: [],
      runtime_s: 0.05,
      starts: [
        { start: [0, 0, 0, 0], theta, nll: 60, converged: true, message: "ok", n_iter: 1, n_evals: 2, iterates: [theta], objective: [60], boundary: false, error: null },
      ],
    },
  };
}

function slice(runtime: number, fixed: number[]): SliceResponse {
  return {
    pair: [0, 1],
    names: ["alpha01", "beta01"],
    grid_i: [0, 1, 2],
    grid_j: [0, 1, 2],
    loglik: [
      [-1, -2, -3],
      [-1, -2, -3],
      [-1, -2, -3],
    ],
    fixed,
    n: 3,
    runtime_s: runtime,
    label: "conditional log likelihood",
  };
}

const FIT_A = covFit(615, [-1.1, 0.7, -0.9, -0.5], [0.1, 0.2, 0.3]);
const FIT_B = covFit(616, [-0.4, 1.3, -0.2, -1.1], [0.9, -0.8, 0.7]);

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((res) => (resolve = res));
  return { promise, resolve };
}

const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });

describe("Lab 3 likelihood slice invalidation", () => {
  let sliceBodies: Array<{ theta: number[]; x: number[] }>;
  let sliceSignals: AbortSignal[];
  let pendingSlices: Array<ReturnType<typeof deferred<Response>>>;
  beforeEach(() => {
    sliceBodies = [];
    sliceSignals = [];
    pendingSlices = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit) => {
        const body = JSON.parse(String(init.body));
        if (url.endsWith("/api/covariate/fit")) return json(body.seed === 615 ? FIT_A : FIT_B);
        if (url.endsWith("/api/optimization/slice")) {
          sliceBodies.push(body);
          sliceSignals.push(init.signal as AbortSignal);
          const d = deferred<Response>();
          pendingSlices.push(d);
          return d.promise;
        }
        throw new Error(`unexpected request ${url}`);
      }),
    );
  });
  afterEach(() => vi.unstubAllGlobals());

  async function openCovariateAndFit(user: ReturnType<typeof userEvent.setup>) {
    render(<Learning />);
    await user.click(screen.getByRole("radio", { name: "Covariate HMM" }));
    await user.click(screen.getByRole("button", { name: /Simulate & fit/ }));
    await screen.findByRole("button", { name: /Compute slice/ });
  }

  async function changeSeedAndRefit(user: ReturnType<typeof userEvent.setup>, seed: number) {
    fireEvent.change(screen.getByLabelText("Seed"), { target: { value: String(seed) } });
    await user.click(screen.getByRole("button", { name: /Simulate & fit/ }));
  }

  it("clears a completed slice when the seed changes and the model is refit", async () => {
    const user = userEvent.setup();
    await openCovariateAndFit(user);
    await user.click(screen.getByRole("button", { name: /Compute slice/ }));
    await act(async () => pendingSlices[0].resolve(json(slice(0.11, FIT_A.fit.theta!))));
    expect(screen.getByRole("img", { name: /Conditional log-likelihood slice/ })).toBeInTheDocument();
    expect(screen.getByText(/grid computed in 0\.11 s/)).toBeInTheDocument();
    expect(sliceBodies[0].theta).toEqual(FIT_A.fit.theta);

    await changeSeedAndRefit(user, 616);
    // The old surface is gone; the card is back to its "on request" state for the new fit.
    await waitFor(() => expect(screen.queryByRole("img", { name: /Conditional log-likelihood slice/ })).not.toBeInTheDocument());
    expect(screen.queryByText(/grid computed in 0\.11 s/)).not.toBeInTheDocument();
    expect(screen.getByText(/Computed only on request/)).toBeInTheDocument();

    // A new slice is computed from the new fit's data and estimate.
    await user.click(screen.getByRole("button", { name: /Compute slice/ }));
    expect(sliceBodies[1].theta).toEqual(FIT_B.fit.theta);
    expect(sliceBodies[1].x).toEqual(FIT_B.x);
    await act(async () => pendingSlices[1].resolve(json(slice(0.22, FIT_B.fit.theta!))));
    expect(screen.getByText(/grid computed in 0\.22 s/)).toBeInTheDocument();
  });

  it("aborts and ignores a slice still pending when a new fit arrives", async () => {
    const user = userEvent.setup();
    await openCovariateAndFit(user);
    await user.click(screen.getByRole("button", { name: /Compute slice/ }));
    expect(sliceSignals[0].aborted).toBe(false);

    await changeSeedAndRefit(user, 616);
    await waitFor(() => expect(sliceSignals[0].aborted).toBe(true));

    // The old request completes late anyway; its surface must not appear under the new fit.
    await act(async () => pendingSlices[0].resolve(json(slice(0.33, FIT_A.fit.theta!))));
    expect(screen.queryByText(/grid computed in 0\.33 s/)).not.toBeInTheDocument();
    expect(screen.queryByRole("img", { name: /Conditional log-likelihood slice/ })).not.toBeInTheDocument();
    expect(screen.getByText(/Computed only on request/)).toBeInTheDocument();
  });
});
