#!/usr/bin/env node
/* Automatic optimizer (§7A.3).
   Objective (lower is better): false page turns weigh by far the most, then turns caught,
   then gaze error, then turn timing.
   Search: random trials, then sep-CMA-ES refinement. Fixed seeds. Writes history JSON.

   Usage:
     node tools/optimize.js [--trials 120] [--sessions 150] [--seed 1] [--out tools/opt-history.json]
   Search uses a few hundred sessions per trial so the loop can finish; the winner is
   re-scored on 5,000 sessions by tools/run-all.js. */
"use strict";
const fs = require("fs");
const path = require("path");
const GT = require("./lib/load-core");
const { rng, pick } = require("./lib/rng");
const { runMonteCarlo, shippedCfg } = require("./montecarlo");
const { cmaes } = require("./cmaes");
const { objective } = require("./lib/session");

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

const SPACE = [
  { k: "endzone.endDwell", lo: 0.45, hi: 1.05 },
  { k: "endzone.stillMax", lo: 0.03, hi: 0.1 },
  { k: "endzone.approachMin", lo: 0.12, hi: 0.4 },
  { k: "endzone.zoneScale", lo: 0.7, hi: 1.6 },
  { k: "detector.nearEndFrac", lo: 0.55, hi: 0.95 },
  { k: "detector.upAmp", lo: 0.22, hi: 0.45 },
  { k: "detector.settleTime", lo: 0.3, hi: 0.8 },
  { k: "detector.minPageTime", lo: 3, hi: 8 },
  { k: "detector.cooldown", lo: 1.0, hi: 2.4 },
  { k: "filter.minCutoff", lo: 0.5, hi: 1.8 },
  { k: "filter.beta", lo: 1.2, hi: 4.5 },
  { k: "pipeline.fixCutoff", lo: 0.4, hi: 1.2 },
  { k: "pipeline.sacCutoff", lo: 1.6, hi: 3.5 },
  { k: "pipeline.offRange", lo: 0.22, hi: 0.5 },
  { k: "pipeline.driftGain", lo: 0.15, hi: 0.6 },
  { k: "driftGain", lo: 0.25, hi: 0.75 },
  { k: "hmm.sigmaY", lo: 0.03, hi: 0.07 },
];

function getPath(cfg, k) {
  const [a, b] = k.split(".");
  return b ? cfg[a][b] : cfg[a];
}
function setPath(cfg, k, v) {
  const [a, b] = k.split(".");
  if (b) cfg[a][b] = v;
  else cfg[a] = v;
}

function vecToCfg(x, base) {
  const cfg = JSON.parse(JSON.stringify(base));
  SPACE.forEach((s, i) => setPath(cfg, s.k, x[i]));
  cfg.endzone.lineGate = true;
  return cfg;
}

function cfgToVec(cfg) {
  return SPACE.map((s) => getPath(cfg, s.k));
}

function scoreSummary(sum) {
  return objective({
    recall: sum.recall.median,
    falsePerHour: sum.falsePerHour.median * 0.35 + sum.falsePerHour.worst5 * 0.65,
    medianGaze: sum.medianGaze.median,
    medianTiming: sum.medianTiming.median,
  });
}

async function evalCfg(cfg, sessions, seed) {
  const { summary } = await runMonteCarlo({ sessions, seed, cfg, workers: undefined });
  return { summary, score: scoreSummary(summary) };
}

async function optimize(opts = {}) {
  const trials = Number(opts.trials || 120);
  const sessions = Number(opts.sessions || 150);
  const seed = Number(opts.seed || 1);
  const rand = rng(seed);
  const base = shippedCfg();
  const history = [];
  let best = null;
  const randomN = Math.max(40, Math.floor(trials * 0.7));
  console.log(`Random search: ${randomN} trials × ${sessions} simulated sessions, seed ${seed}`);
  for (let i = 0; i < randomN; i++) {
    const x = SPACE.map((s) => pick(rand, s.lo, s.hi));
    const cfg = vecToCfg(x, base);
    const ev = await evalCfg(cfg, sessions, seed + 11);
    const row = { i, kind: "random", score: ev.score, x, recall: ev.summary.recall, falsePerHour: ev.summary.falsePerHour, medianGaze: ev.summary.medianGaze };
    history.push(row);
    if (!best || ev.score < best.score) best = { score: ev.score, cfg, summary: ev.summary, x };
    if (i % 10 === 0 || ev.score === best.score) {
      console.log(`  trial ${i + 1}/${randomN}  score ${ev.score.toFixed(3)}  best ${best.score.toFixed(3)}  false/h med ${ev.summary.falsePerHour.median.toFixed(2)} worst5 ${ev.summary.falsePerHour.worst5.toFixed(2)}`);
    }
  }

  const remain = Math.max(0, trials - randomN);
  const gens = Math.max(4, Math.ceil(remain / (4 + Math.floor(3 * Math.log(SPACE.length)))));
  console.log(`CMA-ES refinement: ${gens} generations`);
  // CMA-ES calls fn synchronously; wrap by running a tiny session count inline on the main thread.
  const { evalSession } = require("./lib/session");
  const { drawScenario } = require("./lib/scenario");
  const { evalTrackScenario } = require("./lib/track-sim");
  function syncScore(x) {
    const cfg = vecToCfg(x, base);
    const r = rng(seed + 99);
    const rows = [];
    const n = Math.min(80, sessions);
    for (let i = 0; i < n; i++) {
      const sc = drawScenario(r, seed * 50 + i);
      const read = evalSession(sc, cfg);
      const track = evalTrackScenario(sc);
      rows.push({
        recall: read.recall,
        falsePerHour: read.falsePerHour,
        medianTiming: read.medianTiming,
        medianGaze: read.medianGaze,
        sameSpot: track.same.medianSpot,
      });
    }
    const rec = GT.median(rows.map((q) => q.recall));
    const fp = GT.median(rows.map((q) => q.falsePerHour));
    const fp5 = GT.quantile(rows.map((q) => q.falsePerHour), 0.95);
    const gaze = GT.median(rows.map((q) => q.medianGaze));
    const timing = GT.median(rows.map((q) => q.medianTiming));
    return objective({ recall: rec, falsePerHour: 0.35 * fp + 0.65 * fp5, medianGaze: gaze, medianTiming: timing });
  }
  const cma = cmaes(syncScore, best.x, {
    rand,
    lo: SPACE.map((s) => s.lo),
    hi: SPACE.map((s) => s.hi),
    gens,
    sigma: 0.18,
    onGen: (h) => console.log(`  cma gen ${h.gen}  best ${h.best.toFixed(3)}  sigma ${h.sigma.toFixed(3)}`),
  });
  history.push({ kind: "cmaes", history: cma.history, best: cma.best.f });
  const cmaCfg = vecToCfg(cma.best.x, base);
  const cmaEv = await evalCfg(cmaCfg, sessions, seed + 11);
  if (cmaEv.score < best.score) best = { score: cmaEv.score, cfg: cmaCfg, summary: cmaEv.summary, x: cma.best.x };

  // Baseline comparison on the same seed.
  const baseline = shippedCfg();
  baseline.pipeline = Object.assign({}, baseline.pipeline, {
    adaptiveSmooth: false,
    outlierReject: false,
    offscreenRobust: false,
    hmmDecode: false,
    lineDrift: false,
    fusionPerRegion: false,
  });
  baseline.endzone.lineGate = false;
  const baseEv = await evalCfg(baseline, sessions, seed + 11);
  return { best, history, baseline: baseEv, trials: randomN, sessions, seed };
}

async function main() {
  const out = arg("--out", path.join(__dirname, "opt-history.json"));
  const result = await optimize({
    trials: Number(arg("--trials", "120")),
    sessions: Number(arg("--sessions", "150")),
    seed: Number(arg("--seed", "1")),
  });
  fs.writeFileSync(out, JSON.stringify(result, null, 2));
  fs.writeFileSync(path.join(__dirname, "winning-config.json"), JSON.stringify(result.best.cfg, null, 2));
  console.log("\nBest score", result.best.score.toFixed(3), "baseline", result.baseline.score.toFixed(3));
  console.log("Wrote", out);
}

module.exports = { optimize, SPACE, vecToCfg, scoreSummary };
if (require.main === module) main().catch((e) => {
  console.error(e);
  process.exit(1);
});
