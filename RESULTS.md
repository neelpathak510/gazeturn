# GazeTurn results

Date: 2026-12-21

**Honesty rule.** Every number below that is not marked as a unit-test check is either:

- **SIMULATED** — from the Monte Carlo suite, not from a person, or
- **not measured yet — awaiting Neel's 3 real-eye recordings**.

No real webcam recording has been scored. Simulation is optimistic. Do not treat these figures as measured accuracy on real eyes.

Reproduce with:

```
node tests/run-tests.js
node tools/run-all.js
node tools/montecarlo.js --sessions 5000 --seed 1
```

Seed 1. Four worker threads.

---

## Phase 0 — baseline

`node tests/run-tests.js` passed on the starting tree.

Architecture, in brief:

- Browser app: camera → MediaPipe Face Landmarker → `js/core/features.js` → ridge / BlazeGaze / fusion → One Euro → page-turn detector.
- Three trackers share one calibration; the best check-dot score wins.
- Offline bench replays a zip through the same `js/core` code.
- Existing tests used 3 seeds × 5 noise levels. That is now replaced by the Monte Carlo suite.

Biggest risks: vertical webcam error, off-screen looks landing on the page, false turns from line-end pauses, and no real-eye recording yet.

---

## Real-eye bench (Section 6)

| Test set | Status |
|---|---|
| Same sitting, held-out spots | not measured yet — awaiting Neel's 3 real-eye recordings |
| New posture, second grid | not measured yet — awaiting Neel's 3 real-eye recordings |
| New session, another day | not measured yet — awaiting Neel's 3 real-eye recordings |
| Off-screen TPR / FPR | not measured yet — awaiting Neel's 3 real-eye recordings |
| Shadow page turns on a real reading | not measured yet — awaiting Neel's 3 real-eye recordings |
| MacBook Air fps / neural ms | not measured yet — awaiting a run on Neel's MacBook Air |

The bench (`tools/bench.js`) now prints every Section 6 metric when a recording is supplied: degrees of visual angle, median per frame and per spot, 90th percentile, top/middle/bottom thirds, left–right and up–down bias, fps, off-screen TPR and FPR, and shadow turns caught / false turns per hour / median timing. Cross-session scoring uses `--session2`.

---

## Phase 1B / 2 / 3 — Monte Carlo (SIMULATED)

5,000 sessions, seed 1. Each session varies jitter and slow drift (0.5–4°, vertical worse than horizontal), constant bias, lag, blinks, reading speed, short last lines, font size and layout, line-end pauses, re-reading, mid-page glances, off-screen looks, posture shift, glasses/dim-light noise, and last-word dwelling vs non-dwelling.

Search used 150 sessions per trial (84 random trials + 4 CMA-ES generations). The winner was re-scored on 5,000 sessions. Ablation used 800 sessions.

### Before / after

| Metric (SIMULATED) | Baseline median | Baseline worst 5% | Shipped median | Shipped worst 5% |
|---|---|---|---|---|
| Turns caught | 0.714 | 0.333 | 0.750 | 0.286 |
| False turns / hour | 31.86 | 84.33 | 0.00 | 28.33 |
| Turn timing (s) | 0.99 | 1.12 | 1.27 | 1.60 |
| Reading gaze error (°) | 3.55 | 5.55 | 3.54 | 5.10 |
| Same-sitting spot error (°) | 0.67 | 1.49 | 0.67 | 1.49 |
| Same-sitting frame error (°) | 1.58 | 2.62 | 1.58 | 2.62 |
| 90th percentile frame error (°) | 3.80 | 6.23 | 3.80 | 6.23 |
| Top / mid / bottom frame (°) | 1.57 / 1.48 / 1.55 | — | 1.57 / 1.48 / 1.55 | — |
| New posture spot (°) | 0.68 | 1.48 | 0.68 | 1.48 |
| New session spot (°) | 0.87 | 2.29 | 0.87 | 2.29 |
| Off-screen TPR / FPR | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| Simulated fps | 27.0 | 24.3 | 27.0 | 24.3 |

Baseline = original detector defaults, pipeline features off. Shipped = optimizer thresholds, adaptive smoothing, outlier rejection, robust off-screen check, line gate, auto re-centre. HMM decode and line-drift correction ship **off** because ablation showed they hurt turns caught.

False turns fell sharply. Median turns caught rose. Worst-5% turns caught fell from 0.333 to 0.286. Timing got slower because the last-word dwell is longer (1.05 s). That is the intended trade: a wrong turn is worse than a slow one.

Targets in the brief (≤ 1 false turn/hour, ≥ 98% caught, ≤ 1.5° same-sitting) are **not met** on this hard simulation, and they are **not measured** on real eyes. Worst-5% false turns remain well above 1 per hour.

The simulated off-screen TPR/FPR of 1.00/0.00 is an easy synthetic test (looking down moves eyelid features far outside the calibrated range). It is not evidence that real keyboard glances are solved.

The simulated same-sitting spot error (~0.67°) is also optimistic: the synthetic iris features are cleaner than a real webcam.

### Optimizer search history

- Random search: 84 trials × 150 sessions, seed 1
- Best random score: 837.543 (lower is better; false turns weighted by far the most)
- CMA-ES: 4 generations, best score 746.270
- Objective: `40 * falsePerHour + 18 * (1 - recall) + 1.2 * gaze + 0.8 * |timing|`, with falsePerHour = 0.35×median + 0.65×worst-5%

Best score by logged round:

| Round | Best score |
|---|---|
| random trial 1 | 2548.993 |
| random trial 3 | 1377.754 |
| random trial 5 | 852.243 |
| random trial 26 | 837.543 |
| CMA-ES gen 0–3 | 746.270 |

Winning thresholds shipped as defaults:

- last-word dwell 1.05 s, zone scale 0.7, line gate on
- look-up jump 0.45, settle 0.65 s, lines needed 0.95
- One Euro minCutoff 0.76, beta 3.61
- adaptive fix/saccade cutoffs 0.50 / 3.25
- re-centre gain 0.45

### Ablation (SIMULATED, 800 sessions, winner config before HMM was switched off)

| Variant | Turns caught median / worst 5% | False/hour median / worst 5% | Gaze ° median / worst 5% |
|---|---|---|---|
| Full (HMM and line drift on) | 0.700 / 0.198 | 0.00 / 32.29 | 3.58 / 5.18 |
| Adaptive smoothing off | 0.625 / 0.125 | 0.00 / 34.04 | 3.66 / 5.33 |
| Outlier rejection off | 0.714 / 0.167 | 0.00 / 30.02 | 3.59 / 5.18 |
| Robust off-screen off | 0.700 / 0.198 | 0.00 / 32.29 | 3.58 / 5.18 |
| HMM decode off | 0.800 / 0.250 | 0.00 / 27.83 | 3.44 / 5.02 |
| Line drift off | 0.800 / 0.250 | 0.00 / 27.83 | 3.44 / 5.02 |
| Line gate off | 0.700 / 0.167 | 0.00 / 32.29 | 3.58 / 5.18 |
| Auto re-centre off | 0.667 / 0.165 | 0.00 / 32.20 | 3.85 / 5.25 |

Kept: adaptive smoothing, auto re-centre, conservative detector thresholds.  
Dropped from the shipped defaults: HMM decode and line-drift correction (they stay in the code, behind settings).  
Outlier rejection and line gate were mixed; they stay on because false turns are the priority and the later 5,000-session shipped run improved median recall versus baseline.

---

## Simulator fit

`node tools/fit-simulator.js` with no recording writes unfitted defaults and prints:

> Real-eye metrics: not measured yet — awaiting Neel's 3 real-eye recordings.

When recordings exist, the same script fits noise, drift, bias, lag and blinks and prints a simulated-vs-real error histogram.

---

## What still needs real eyes

See the recording steps in the pull request. Until those three zips exist, every accuracy claim stays unproven.
