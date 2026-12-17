import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../test/preset_inference.json";
import ModelInference from "./ModelInference";

vi.mock("../components/Plot", () => ({
  Plot: ({ ariaLabel }: { ariaLabel: string }) => <div role="img" aria-label={ariaLabel} />,
}));

const heading = () => screen.getByRole("heading", { name: /Worked recurrence/ }).textContent;

describe("Lab 1 canonical selection", () => {
  let fetchMock: ReturnType<typeof vi.fn>;
  beforeEach(() => {
    fetchMock = vi.fn(async () => new Response(JSON.stringify(fixture), { status: 200, headers: { "content-type": "application/json" } }));
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("opens the preset at time 1, state 1 in the smoothing view", async () => {
    render(<ModelInference />);
    await waitFor(() => expect(heading()).toContain("Smoothing, t = 1, state 1"));
    // filtering vs smoothing at t = 1 uses the real trace values
    expect(screen.getAllByText(/0\.2000/).length).toBeGreaterThan(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const req = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(req.obs).toEqual([0, 1, 1, 1, 1]);
  });

  it("keeps the selection when switching views and follows table clicks", async () => {
    const user = userEvent.setup();
    render(<ModelInference />);
    await waitFor(() => expect(heading()).toContain("t = 1"));
    await user.click(screen.getByRole("button", { name: "Select time 4, state 0" }));
    expect(heading()).toContain("Smoothing, t = 4, state 0");
    for (const v of ["Forward", "Backward", "Viterbi"]) {
      await user.click(screen.getByRole("radio", { name: v }));
      expect(heading()).toContain(`${v}, t = 4, state 0`);
    }
    // display changes never re-request data
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("moves the selection with arrow keys on the trellis", async () => {
    render(<ModelInference />);
    await waitFor(() => expect(heading()).toContain("t = 1"));
    const grid = screen.getByRole("grid");
    fireEvent.keyDown(grid, { key: "ArrowRight" });
    fireEvent.keyDown(grid, { key: "ArrowRight" });
    fireEvent.keyDown(grid, { key: "ArrowUp" });
    expect(heading()).toContain("t = 3, state 0");
    fireEvent.keyDown(grid, { key: "End" });
    expect(heading()).toContain("t = 5, state 0");
  });

  it("steps the Viterbi traceback one pointer at a time", async () => {
    const user = userEvent.setup();
    render(<ModelInference />);
    await waitFor(() => expect(heading()).toContain("t = 1"));
    await user.click(screen.getByRole("radio", { name: "Viterbi" }));
    await user.click(screen.getByRole("button", { name: "Start at t = T" }));
    expect(heading()).toContain("Viterbi, t = 5, state 1"); // path ends in state 1
    await user.click(screen.getByRole("button", { name: "Follow pointer ←" }));
    expect(heading()).toContain("Viterbi, t = 4, state 1");
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row").length).toBe(6);
  });

  it("shows a structured error with retry when the server fails", async () => {
    fetchMock.mockImplementationOnce(
      async () => new Response(JSON.stringify({ request_id: "x1", error: { code: "internal_error", message: "Unexpected server error; please retry.", fields: [] } }), { status: 500 }),
    );
    const user = userEvent.setup();
    render(<ModelInference />);
    expect(await screen.findByText(/Request failed \(internal_error\)/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry with the same inputs" }));
    await waitFor(() => expect(heading()).toContain("t = 1"));
  });
});
