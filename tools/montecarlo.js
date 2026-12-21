#!/usr/bin/env node
/* Monte Carlo reading + tracking suite. Uses js/core exactly as the site does.
   Usage:
     node tools/montecarlo.js [--sessions 5000] [--seed 1] [--config path.json] [--out results.json]
   Reports median and worst 5% of every Section 6 metric. All numbers are SIMULATED. */
"use strict";
const fs = require("fs");
const path = require("path");
const GT = require("./lib/load-core");
const { runPool, poolSize } = require("./lib/pool");
const { DEFAULT_NOISE } = require("./lib/scenario");

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

function shippedCfg(over) {
  const S = GT.SHIPPED;
  return Object.assign(
    {
      method: S.method,
      filter: Object.assign({}, S.filter),
      pipeline: Object.assign({}, S.pipeline),
      detector: Object.assign({}, S.detector),
      endzone: Object.assign({}, S.endzone),
      hmm: Object.assign({}, S.hmm),
      driftGain: S.driftGain,
      recentre: true,
    },
    over || {}
  );
}

function summarize(rows) {
  const D = GT.metrics.distSummary;
  const col = (k, worse) => D(rows.map((r) => r[k]), worse);
  return {
    n: rows.length,
    simulated: true,
    recall: col("recall", "low"),
    falsePerHour: col("falsePerHour", "high"),
    medianTiming: col("medianTiming", "high"),
    medianGaze: col("medianGaze", "high"),
    p90Gaze: col("p90Gaze", "high"),
    sameSpot: col("sameSpot", "high"),
    sameFrame: col("sameFrame", "high"),
    sameP90: col("sameP90", "high"),
    sameTop: col("sameTop", "high"),
    sameMid: col("sameMid", "high"),
    sameBottom: col("sameBottom", "high"),
    sameBiasX: col("sameBiasX", "high"),
    sameBiasY: col("sameBiasY", "high"),
    postureSpot: col("postureSpot", "high"),
    sessionSpot: col("sessionSpot", "high"),
    offTpr: col("offTpr", "low"),
    offFpr: col("offFpr", "high"),
    fps: col("fps", "low"),
  };
}

function printSummary(title, s) {
  const f = (d, digits = 2) => (d && Number.isFinite(d.median) ? `${d.median.toFixed(digits)} / worst5 ${d.worst5.toFixed(digits)}` : "–");
  console.log(`\n${title}  [SIMULATED, n=${s.n}]`);
  console.log(`  turns caught          ${f(s.recall, 3)}`);
  console.log(`  false turns / hour    ${f(s.falsePerHour, 2)}`);
  console.log(`  turn timing (s)       ${f(s.medianTiming, 2)}`);
  console.log(`  reading gaze error °  ${f(s.medianGaze, 2)}`);
  console.log(`  same-sitting spot °   ${f(s.sameSpot, 2)}`);
  console.log(`  same-sitting frame °  ${f(s.sameFrame, 2)}`);
  console.log(`  90th percentile °     ${f(s.sameP90, 2)}`);
  console.log(`  top / mid / bottom °  ${s.sameTop.median.toFixed(2)} / ${s.sameMid.median.toFixed(2)} / ${s.sameBottom.median.toFixed(2)}`);
  console.log(`  new posture spot °    ${f(s.postureSpot, 2)}`);
  console.log(`  new session spot °    ${f(s.sessionSpot, 2)}`);
  console.log(`  off-screen TPR / FPR  ${f(s.offTpr, 3)}   ${f(s.offFpr, 3)}`);
  console.log(`  fps                   ${f(s.fps, 1)}`);
}

async function runMonteCarlo(opts = {}) {
  const sessions = Number(opts.sessions || 5000);
  const seed = Number(opts.seed || 1);
  const cfg = opts.cfg || shippedCfg();
  const noise = opts.noise || DEFAULT_NOISE;
  const workers = poolSize(opts.workers);
  const per = Math.ceil(sessions / workers);
  const jobs = [];
  let left = sessions;
  for (let w = 0; w < workers && left > 0; w++) {
    const n = Math.min(per, left);
    jobs.push({ n, seed: seed + w * 17, cfg, noise });
    left -= n;
  }
  const t0 = Date.now();
  const chunks = await runPool(path.join(__dirname, "mc-worker.js"), jobs, { workers });
  const rows = chunks.flat();
  const summary = summarize(rows);
  summary.ms = Date.now() - t0;
  summary.workers = workers;
  summary.seed = seed;
  return { summary, rows };
}

async function main() {
  const sessions = Number(arg("--sessions", "5000"));
  const seed = Number(arg("--seed", "1"));
  let cfg = shippedCfg();
  const cpath = arg("--config", null);
  if (cpath) cfg = Object.assign(cfg, JSON.parse(fs.readFileSync(cpath, "utf8")));
  let noise = DEFAULT_NOISE;
  const npath = arg("--noise", null);
  if (npath) noise = Object.assign({}, DEFAULT_NOISE, JSON.parse(fs.readFileSync(npath, "utf8")));
  const { summary } = await runMonteCarlo({ sessions, seed, cfg, noise });
  printSummary("Monte Carlo", summary);
  console.log(`\n${summary.n} sessions in ${(summary.ms / 1000).toFixed(1)} s on ${summary.workers} workers. Seed ${seed}.`);
  const out = arg("--out", null);
  if (out) fs.writeFileSync(out, JSON.stringify(summary, null, 2));
}

module.exports = { runMonteCarlo, summarize, shippedCfg, printSummary, DEFAULT_NOISE };
if (require.main === module) main().catch((e) => {
  console.error(e);
  process.exit(1);
});
