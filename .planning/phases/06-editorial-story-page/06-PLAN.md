# Phase 6 Plan: Editorial 4-Step CUDA Optimization Story Page (Mubien-Inspired)

## Objective
Build a static, single-page interactive walkthrough in `web/` (Vite + React + TypeScript + Tailwind CSS + GSAP + Framer Motion) telling the 4-step CUDA optimization story on NVIDIA Tesla T4 (`sm_75`), driven strictly by `results/*.csv` with `mubien.com`-inspired editorial typography, hairline architectural grids, and frame-by-frame motion choreography.

## Scope & Files
- `scripts/sync_story_data.py` — Parses `results/benchmarks.csv`, `results/attention_scaling.csv`, and `results/attention_progression.csv` into `web/src/data/storyData.ts` (zero hardcoded/fabricated numbers).
- `web/` — Standalone Vite + React + TypeScript + Tailwind CSS static app:
  - `web/index.html` (Google Fonts: `Syne`, `Space Grotesk`, `JetBrains Mono`)
  - `web/src/index.css` (`#0A0A0A` canvas, `#F4F3EE` bone-white text, `#222222` hairlines, `#FF2A00` electric vermilion accent, `tabular-nums`)
  - `web/src/data/storyData.ts` (generated from `results/*.csv` + verified `ncu` counters + focused 8–15 line CUDA `+`/`-` diffs)
  - `web/src/components/TopBar.tsx` (fixed minimal top bar: `01 / 04` counter, repo link, `Prev` / `Next` controls)
  - `web/src/components/Hero.tsx` (oversized display intro, `NVIDIA Tesla T4 · sm_75 · Turing` badge, `93.04%` FP32 / `76.66%` FP16 TC headline ratios, `Start Walkthrough →` CTA)
  - `web/src/components/StepView.tsx` (asymmetric 2-column grid, GSAP masked line reveals, animated `tabular-nums` counter, 3 `ncu` telemetry pills, custom morphing SVG chart, focused CUDA `+`/`-` diff block)
  - `web/src/components/ComparisonChart.tsx` (custom high-contrast SVG chart with smooth GSAP/Framer bar/series morphing across steps and `cuBLAS` reference lines)
  - `web/src/components/CodeDiff.tsx` (monospace syntax-highlighted 8–15 line CUDA `+`/`-` diff block)
  - `web/src/App.tsx` (Hero + 4-step state machine, `ArrowLeft` / `ArrowRight` keyboard navigation, Framer Motion `AnimatePresence` + GSAP timeline transitions)

## Tasks

### Task 6.1: Create `scripts/sync_story_data.py` & Scaffold `web/`
- Initialize `web/` with Vite + React + TypeScript + Tailwind CSS + `gsap` + `framer-motion`.
- Configure Google Fonts (`Syne`, `Space Grotesk`, `JetBrains Mono`) and `#0A0A0A` / `#F4F3EE` / `#222222` / `#FF2A00` design tokens.
- Run `python scripts/sync_story_data.py` to generate `web/src/data/storyData.ts` from `results/*.csv` verbatim (marking `06b`, `06c`, and `N=1024..8192` scaling as `TBD` until T4 CSVs are populated).

### Task 6.2: Implement Mubien-Inspired Editorial Layout & Frame-by-Frame Motion
- Build `TopBar`, `Hero`, `StepView`, `ComparisonChart`, and `CodeDiff`.
- Implement GSAP frame-by-frame choreography (`[0.16, 1, 0.3, 1]` / `power4.out` masked line reveals, hairline `scaleX` draw-ins, animated `tabular-nums` GFLOPS/latency counters, and smooth SVG chart morphing between Steps `01`–`04`).
- Wire `ArrowRight` / `ArrowLeft` keyboard navigation and responsive stacking for mobile vs. `1280px+` desktop grid.

### Task 6.3: Build & Verify Static Output
- Run `npm run build` in `web/` and verify zero TypeScript or Vite bundler errors.
- Cross-check every number rendered in `storyData.ts` against `results/benchmarks.csv` verbatim.
- Verify live rendered app in headless/DevTools browser (zero console errors, desktop + mobile layout, keyboard & button step transitions).
