"""Browser smoke test of the production build served by FastAPI.

    python scripts/smoke_browser.py --base http://127.0.0.1:8000 --out <screenshot dir>

Uses Playwright with the locally installed Chrome (channel="chrome"). Exits non-zero
if any check fails or the page logs a console error.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    t0 = time.perf_counter()
    try:
        fn()
        RESULTS.append((name, True, f"{time.perf_counter() - t0:.2f}s"))
    except Exception as err:  # report and continue
        RESULTS.append((name, False, f"{type(err).__name__}: {str(err).splitlines()[0][:200]}"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--labs", default="1,2,3,4,5")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    labs = {int(x) for x in args.labs.split(",")}

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": args.width, "height": 1000})
        errors: list[str] = []
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        base = args.base.rstrip("/")

        if 1 in labs:
            def lab1_preset():
                page.goto(f"{base}/model")
                expect(page.get_by_text("Worked recurrence: Smoothing, t = 1, state 1")).to_be_visible(timeout=20000)
                expect(page.locator(".react-flow__node-state")).to_have_count(10)
                page.screenshot(path=str(args.out / "lab1_preset.png"), full_page=True)

            def lab1_linked_selection():
                page.locator(".react-flow__node-state").nth(5).click()  # t=3, state 1 (nodes ordered t, then k)
                expect(page.get_by_text("Worked recurrence: Smoothing, t = 3, state 1")).to_be_visible()
                page.get_by_role("radio", name="Forward").click()
                expect(page.get_by_text("Worked recurrence: Forward, t = 3, state 1")).to_be_visible()
                page.get_by_role("grid").focus()
                page.keyboard.press("ArrowLeft")
                page.keyboard.press("ArrowUp")
                expect(page.get_by_text("Worked recurrence: Forward, t = 2, state 0")).to_be_visible()
                page.get_by_role("button", name="Select time 5, state 0").click()
                expect(page.get_by_text("Worked recurrence: Forward, t = 5, state 0")).to_be_visible()
                page.get_by_role("radio", name="Viterbi").click()
                expect(page.get_by_text("Worked recurrence: Viterbi, t = 5, state 0")).to_be_visible()
                page.screenshot(path=str(args.out / "lab1_viterbi.png"), full_page=True)

            def lab1_simulate():
                page.get_by_role("radio", name="Simulate").click()
                page.get_by_role("button", name="Simulate & run inference").click()
                expect(page.locator(".react-flow__node-state")).to_have_count(24, timeout=20000)
                page.get_by_label("Reveal simulated truth").check()
                expect(page.locator(".react-flow__node-row", has_text="truth").first).to_be_visible()
                expect(page.locator(".react-flow__node-row", has_text="truth")).to_have_count(12)
                page.get_by_role("radio", name="Backward").click()
                page.get_by_role("button", name="Start").click()
                expect(page.get_by_text("computed through t = 12")).to_be_visible()
                page.get_by_role("button", name="← Compute t − 1").click()
                expect(page.get_by_text("computed through t = 11")).to_be_visible()
                page.screenshot(path=str(args.out / "lab1_simulated_backward.png"), full_page=True)

            def lab1_refresh_direct():
                page.goto(f"{base}/model")
                page.reload()
                expect(page.get_by_role("heading", name="Model & Inference")).to_be_visible(timeout=20000)

            def lab1_long_upload():
                import random

                rng = random.Random(1)
                rows = "\n".join(f"{rng.randint(0, 1)},{rng.gauss(0, 1):.4f}" for _ in range(100))
                page.goto(f"{base}/model")
                page.get_by_role("radio", name="Upload CSV").click()
                page.locator("input[type=file]").set_input_files(
                    files=[{"name": "long.csv", "mimeType": "text/csv", "buffer": f"observation,covariate\n{rows}\n".encode()}]
                )
                expect(page.get_by_text("100 rows, with covariate")).to_be_visible()
                page.get_by_role("button", name="Run inference on upload").click()
                expect(page.get_by_text("Showing times 1–30 of 100.")).to_be_visible(timeout=20000)
                expect(page.locator(".react-flow__node-state")).to_have_count(60)
                page.get_by_role("button", name="Select time 30, state 0").click()
                page.get_by_role("grid").focus()
                page.keyboard.press("ArrowRight")
                expect(page.get_by_text("Showing times 2–31 of 100.")).to_be_visible()
                expect(page.get_by_text("covariate-driven")).to_be_visible()
                page.screenshot(path=str(args.out / "lab1_upload.png"), full_page=True)

            check("lab1: preset loads with 10 trellis nodes", lab1_preset)
            check("lab1: node/view/keyboard/table selection is linked", lab1_linked_selection)
            check("lab1: simulate T=12, reveal truth, reverse stepping", lab1_simulate)
            check("lab1: direct navigation + refresh", lab1_refresh_direct)
            check("lab1: 100-row CSV upload with covariate, windowed trellis", lab1_long_upload)

        if 2 in labs:
            def lab2():
                page.goto(f"{base}/numerical")
                page.get_by_role("button", name="Run comparison").click()
                expect(page.get_by_text("Numerical underflow at t = 1209")).to_be_visible(timeout=30000)
                page.screenshot(path=str(args.out / "lab2.png"), full_page=True)

            check("lab2: underflow comparison", lab2)

        if 3 in labs:
            def lab3_em():
                page.goto(f"{base}/learning")
                page.get_by_role("button", name="Simulate & fit with EM").click()
                expect(page.get_by_text("Estimated vs true parameters")).to_be_visible(timeout=60000)
                page.screenshot(path=str(args.out / "lab3_em.png"), full_page=True)

            def lab3_cov():
                page.get_by_role("radio", name="Covariate HMM").click()
                page.get_by_role("button", name="Simulate & fit").click()
                expect(page.get_by_text("Switching probability curves")).to_be_visible(timeout=60000)
                expect(page.get_by_text("Optimizer status")).to_be_visible()
                page.get_by_role("button", name="Compute slice").click()
                expect(page.get_by_text("grid computed in")).to_be_visible(timeout=60000)
                page.screenshot(path=str(args.out / "lab3_cov.png"), full_page=True)

            def lab3_refit_clears_slice():
                # Review finding: a new fit must discard the previous fit's slice.
                seed = page.get_by_label("Seed", exact=True).filter(visible=True)
                seed.fill("616")
                page.get_by_role("button", name="Simulate & fit").click()
                expect(page.get_by_text("Computed only on request")).to_be_visible(timeout=60000)
                expect(page.get_by_text("grid computed in")).to_have_count(0)
                expect(page.get_by_text("Inputs changed")).to_have_count(0)
                page.get_by_role("button", name="Compute slice").click()
                expect(page.get_by_text("grid computed in")).to_be_visible(timeout=60000)

            check("lab3: EM fit", lab3_em)
            check("lab3: covariate fit + slice", lab3_cov)
            check("lab3: refit with new seed clears slice", lab3_refit_clears_slice)

        if 4 in labs:
            def lab4():
                page.goto(f"{base}/evaluation")
                expect(page.get_by_text("400 attempted fits", exact=True)).to_be_visible(timeout=30000)
                expect(page.locator("text=What the results show")).to_be_visible()
                page.screenshot(path=str(args.out / "lab4.png"), full_page=True)

            check("lab4: study results", lab4)

        if 5 in labs:
            def lab5():
                page.goto(f"{base}/application")
                expect(page.get_by_text("Estimated transition matrix")).to_be_visible(timeout=30000)
                page.screenshot(path=str(args.out / "lab5.png"), full_page=True)

            check("lab5: weather application", lab5)

        def no_horizontal_overflow():
            # The page itself must never scroll sideways; wide content (trellis, KaTeX,
            # tables) scrolls inside its own container. Found on Lab 2 at 390 px in production.
            wide = []
            for route in ("model", "numerical", "learning", "evaluation", "application"):
                page.goto(f"{base}/{route}")
                page.wait_for_load_state("networkidle")
                if route == "numerical":
                    page.get_by_role("button", name="Run comparison").click()
                    expect(page.get_by_text("Numerical underflow at t = 1209")).to_be_visible(timeout=30000)
                sw, cw = page.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
                if sw > cw:
                    wide.append(f"/{route}: {sw} > {cw}")
            if wide:
                raise AssertionError("; ".join(wide))

        check(f"no horizontal page overflow at {args.width} px", no_horizontal_overflow)

        def no_console_errors():
            if errors:
                raise AssertionError("; ".join(errors[:5]))

        check("no console errors", no_console_errors)
        browser.close()

    for name, passed, info in RESULTS:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  ({info})")
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"{len(RESULTS) - n_fail} passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
