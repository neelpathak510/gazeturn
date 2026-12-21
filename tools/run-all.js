#!/usr/bin/env node
/* One command to rerun the offline loop: baseline Monte Carlo, optimize, ablate,
   confirm the winner on 5,000 sessions, fit the simulator if recordings are given.

   Usage:
     node tools/run-all.js
     node tools/run-all.js --recordings a.zip b.zip c.zip
     node tools/run-all.js --quick     # smaller counts, for a smoke check
*/
"use strict";
const fs = require("fs");
const path = require("path");
const { spawnSync } = require("child_process");
const { runMonteCarlo, shippedCfg, printSummary } = require("./montecarlo");
const { optimize } = require("./optimize");
const { ablate, printAblation } = require("./ablate");

function has(flag) {
  return process.argv.includes(flag);
}
function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

function baselineCfg() {
  const cfg = shippedCfg();
  cfg.pipeline = Object.assign({}, cfg.pipeline, {
    adaptiveSmooth: false,
    outlierReject: false,
    offscreenRobust: false,
    hmmDecode: false,
    lineDrift: false,
    fusionPerRegion: false,
  });
  cfg.endzone.lineGate = false;
  cfg.endzone.endDwell = 0.65;
  return cfg;
}

async function main() {
  const quick = has("--quick");
  const seed = Number(arg("--seed", "1"));
  const nEval = quick ? 400 : 5000;
  const nSearch = quick ? 80 : 150;
  const nTrials = quick ? 24 : 120;
  const nAblate = quick ? 200 : 800;
  const outDir = path.join(__dirname, "out");
  fs.mkdirSync(outDir, { recursive: true });

  console.log("=== Baseline Monte Carlo (features off, original dwell) ===");
  const base = await runMonteCarlo({ sessions: nEval, seed, cfg: baselineCfg() });
  printSummary("Baseline", base.summary);
  fs.writeFileSync(path.join(outDir, "baseline.json"), JSON.stringify(base.summary, null, 2));

  console.log("\n=== Optimize ===");
  const opt = await optimize({ trials: nTrials, sessions: nSearch, seed });
  fs.writeFileSync(path.join(outDir, "opt-history.json"), JSON.stringify(opt, null, 2));
  fs.writeFileSync(path.join(__dirname, "winning-config.json"), JSON.stringify(opt.best.cfg, null, 2));

  console.log("\n=== Winner on", nEval, "sessions ===");
  const win = await runMonteCarlo({ sessions: nEval, seed, cfg: opt.best.cfg });
  printSummary("Winner", win.summary);
  fs.writeFileSync(path.join(outDir, "winner.json"), JSON.stringify(win.summary, null, 2));

  console.log("\n=== Ablation ===");
  const table = await ablate({ sessions: nAblate, seed, cfg: opt.best.cfg });
  printAblation(table);
  fs.writeFileSync(path.join(outDir, "ablation.json"), JSON.stringify(table, null, 2));

  const recIdx = process.argv.indexOf("--recordings");
  const recs = [];
  if (recIdx >= 0) {
    for (let i = recIdx + 1; i < process.argv.length && !process.argv[i].startsWith("--"); i++) recs.push(process.argv[i]);
  }
  if (recs.length) {
    spawnSync(process.execPath, [path.join(__dirname, "fit-simulator.js"), ...recs, "--out", path.join(outDir, "fitted-noise.json")], { stdio: "inherit" });
    for (const r of recs) spawnSync(process.execPath, [path.join(__dirname, "bench.js"), r, "--no-neural"], { stdio: "inherit" });
  } else {
    spawnSync(process.execPath, [path.join(__dirname, "fit-simulator.js"), "--out", path.join(outDir, "fitted-noise.json")], { stdio: "inherit" });
  }

  const report = {
    date: new Date().toISOString(),
    seed,
    simulated: true,
    realEyes: "not measured yet — awaiting Neel's 3 real-eye recordings",
    baseline: base.summary,
    winner: win.summary,
    optimizer: { trials: opt.trials, sessions: opt.sessions, bestScore: opt.best.score, baselineScore: opt.baseline.score },
    ablation: table.rows.map((r) => ({
      name: r.name,
      recall: r.summary.recall,
      falsePerHour: r.summary.falsePerHour,
      medianGaze: r.summary.medianGaze,
    })),
    winningConfig: opt.best.cfg,
  };
  fs.writeFileSync(path.join(outDir, "run-all.json"), JSON.stringify(report, null, 2));
  console.log("\nWrote", path.join(outDir, "run-all.json"));
}

if (require.main === module) main().catch((e) => {
  console.error(e);
  process.exit(1);
});
