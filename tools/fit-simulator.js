#!/usr/bin/env node
/* Fit the simulator's noise / drift / bias / lag / blink parameters to real recordings.
   Usage:
     node tools/fit-simulator.js <capture.zip> [more.zip ...] [--out tools/fitted-noise.json]

   Prints a side-by-side comparison of simulated vs real error distributions.
   If no recording is given, writes the default (unfitted) parameters and says so. */
"use strict";
const fs = require("fs");
const path = require("path");
const GT = require("./lib/load-core");
const { loadCapture, prepare, evaluate, makeUnits, samples, vecFor, groupOf } = require("./bench");
const { runMonteCarlo, printSummary } = require("./montecarlo");
const { DEFAULT_NOISE } = require("./lib/scenario");

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

function realErrors(cap) {
  const U = makeUnits(cap.meta);
  const g1 = samples(cap.frames, "grid1", false);
  const pur = samples(cap.frames, "pursuit", false);
  const dots = Array.from(new Set(g1.map((f) => f.tg[0].toFixed(3) + "," + f.tg[1].toFixed(3))));
  const half = new Set(dots.filter((_, i) => i % 2 === 0));
  const train = g1.filter((f) => half.has(f.tg[0].toFixed(3) + "," + f.tg[1].toFixed(3))).concat(pur);
  const test = g1.filter((f) => !half.has(f.tg[0].toFixed(3) + "," + f.tg[1].toFixed(3)));
  if (train.length < 40 || !test.length) return null;
  const fit = GT.fitGaze(train.map((f) => f.vec), train.map((f) => f.tg), train.map(groupOf), { weights: U.weights });
  const frame = [];
  const dx = [];
  const dy = [];
  const dts = [];
  let blinks = 0;
  for (let i = 1; i < cap.frames.length; i++) {
    dts.push(cap.frames[i].t - cap.frames[i - 1].t);
    if (cap.frames[i].blink) blinks++;
  }
  for (const s of test) {
    const p = GT.predict(fit.model, s.vec);
    frame.push(U.err(p, s.tg));
    dx.push(U.dx(p, s.tg));
    dy.push(U.dy(p, s.tg));
  }
  // lag: pursuit frames vs target, best shift 0–6 frames
  const purF = cap.frames.filter((f) => f.ph === "pursuit" && f.st && f.tg && f.vec && !f.blink);
  let bestLag = 0;
  let bestE = Infinity;
  for (let lag = 0; lag <= 6; lag++) {
    const err = [];
    for (let i = lag; i < purF.length; i++) {
      const p = GT.predict(fit.model, purF[i].vec);
      err.push(U.err(p, purF[i - lag].tg));
    }
    const m = GT.median(err);
    if (m < bestE) {
      bestE = m;
      bestLag = lag;
    }
  }
  const fps = GT.metrics.fpsFromTimes(cap.frames.map((f) => f.t));
  return {
    frame,
    median: GT.median(frame),
    p90: GT.quantile(frame, 0.9),
    biasX: GT.median(dx),
    biasY: GT.median(dy),
    sigma: GT.quantile(frame, 0.5),
    lagS: fps ? bestLag / fps : 0,
    blinkRate: cap.frames.length ? blinks / cap.frames.length : 0,
    fps,
  };
}

function fitNoise(stats) {
  const sigma = Math.max(0.5, Math.min(4, stats.median * 0.85));
  return Object.assign({}, DEFAULT_NOISE, {
    sigmaMin: Math.max(0.5, sigma * 0.6),
    sigmaMax: Math.min(4, sigma * 1.6),
    yNoiseMult: Math.abs(stats.biasY) > Math.abs(stats.biasX) ? 1.7 : 1.45,
    biasMax: Math.max(0.4, Math.min(2.5, Math.hypot(stats.biasX, stats.biasY) + 0.4)),
    lagMax: Math.max(0.03, Math.min(0.16, stats.lagS + 0.04)),
    blinkEveryMin: stats.blinkRate > 0.08 ? 2.0 : 2.8,
    blinkEveryMax: stats.blinkRate > 0.08 ? 4.2 : 5.5,
    fitted: true,
    fromMedianDeg: stats.median,
  });
}

function hist(values, edges) {
  const c = edges.slice(0, -1).map(() => 0);
  for (const v of values) {
    for (let i = 0; i < c.length; i++) if (v >= edges[i] && v < edges[i + 1]) c[i]++;
  }
  const n = values.length || 1;
  return c.map((x) => x / n);
}

async function main() {
  const files = process.argv.slice(2).filter((a) => !a.startsWith("--") && a !== arg("--out", null));
  const out = arg("--out", path.join(__dirname, "fitted-noise.json"));
  if (!files.length) {
    const payload = { fitted: false, reason: "not measured yet — awaiting Neel's 3 real-eye recordings", noise: DEFAULT_NOISE };
    fs.writeFileSync(out, JSON.stringify(payload, null, 2));
    console.log("No recording supplied. Simulator is unfitted.");
    console.log("Real-eye metrics: not measured yet — awaiting Neel's 3 real-eye recordings.");
    console.log("Wrote", out);
    return;
  }
  const allFrame = [];
  const statsList = [];
  for (const f of files) {
    const cap = loadCapture(f);
    prepare(cap);
    const st = realErrors(cap);
    if (!st) {
      console.log(f, "could not score");
      continue;
    }
    statsList.push(st);
    allFrame.push(...st.frame);
    console.log(`Real ${path.basename(f)}: median ${st.median.toFixed(2)}°  p90 ${st.p90.toFixed(2)}°  bias ${st.biasX.toFixed(2)}, ${st.biasY.toFixed(2)}  lag ${st.lagS.toFixed(3)} s`);
  }
  if (!statsList.length) {
    console.error("No usable recordings.");
    process.exit(1);
  }
  const merged = {
    median: GT.median(allFrame),
    p90: GT.quantile(allFrame, 0.9),
    biasX: GT.mean(statsList.map((s) => s.biasX)),
    biasY: GT.mean(statsList.map((s) => s.biasY)),
    lagS: GT.mean(statsList.map((s) => s.lagS)),
    blinkRate: GT.mean(statsList.map((s) => s.blinkRate)),
    frame: allFrame,
  };
  const noise = fitNoise(merged);
  fs.writeFileSync(out, JSON.stringify({ fitted: true, noise, real: { median: merged.median, p90: merged.p90, biasX: merged.biasX, biasY: merged.biasY, lagS: merged.lagS } }, null, 2));

  const { rows, summary } = await runMonteCarlo({ sessions: 400, seed: 3, noise });
  printSummary("Fitted simulator (subset)", summary);
  const simFrame = rows.map((r) => r.sameFrame);
  const edges = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 10];
  const hr = hist(allFrame, edges);
  const hs = hist(simFrame, edges);
  console.log("\nSimulated vs real error distribution (same-sitting per-frame, degrees)");
  console.log("  bin        real    sim");
  for (let i = 0; i < hr.length; i++) {
    console.log(`  ${edges[i].toFixed(1)}–${edges[i + 1].toFixed(1)}°   ${(hr[i] * 100).toFixed(1).padStart(5)}%  ${(hs[i] * 100).toFixed(1).padStart(5)}%`);
  }
  console.log(`  median     ${merged.median.toFixed(2)}°   ${GT.median(simFrame).toFixed(2)}°`);
  console.log(`  p90        ${merged.p90.toFixed(2)}°   ${GT.quantile(simFrame, 0.9).toFixed(2)}°`);
  console.log("Wrote", out);
}

if (require.main === module) main().catch((e) => {
  console.error(e);
  process.exit(1);
});
module.exports = { realErrors, fitNoise };
