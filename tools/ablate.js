#!/usr/bin/env node
/* Ablations: switch each shipped feature off and re-score on the same simulated sessions. */
"use strict";
const fs = require("fs");
const path = require("path");
const { runMonteCarlo, shippedCfg, printSummary } = require("./montecarlo");

const FLAGS = [
  ["adaptiveSmooth", "pipeline"],
  ["outlierReject", "pipeline"],
  ["offscreenRobust", "pipeline"],
  ["hmmDecode", "pipeline"],
  ["lineDrift", "pipeline"],
  ["lineGate", "endzone"],
  ["recentre", null],
];

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

async function ablate(opts = {}) {
  const sessions = Number(opts.sessions || 800);
  const seed = Number(opts.seed || 1);
  const base = opts.cfg || shippedCfg();
  const full = await runMonteCarlo({ sessions, seed, cfg: base });
  const rows = [{ name: "full (all features on)", summary: full.summary }];
  for (const [flag, group] of FLAGS) {
    const cfg = JSON.parse(JSON.stringify(base));
    if (group) cfg[group][flag] = false;
    else cfg[flag] = false;
    if (flag === "hmmDecode") cfg.pipeline.lineDrift = false;
    const ev = await runMonteCarlo({ sessions, seed, cfg });
    rows.push({ name: "off: " + flag, summary: ev.summary });
  }
  return { sessions, seed, rows };
}

function printAblation(table) {
  console.log("\nABLATION  [SIMULATED]  median / worst-5%");
  console.log("  variant                 caught          false/h         gaze°");
  for (const r of table.rows) {
    const s = r.summary;
    const a = (d, n = 2) => `${d.median.toFixed(n)}/${d.worst5.toFixed(n)}`;
    console.log(`  ${r.name.padEnd(22)}  ${a(s.recall, 3).padEnd(14)}  ${a(s.falsePerHour).padEnd(14)}  ${a(s.medianGaze)}`);
  }
}

async function main() {
  const table = await ablate({ sessions: Number(arg("--sessions", "800")), seed: Number(arg("--seed", "1")) });
  printAblation(table);
  printSummary("Full configuration", table.rows[0].summary);
  const out = arg("--out", path.join(__dirname, "ablation.json"));
  fs.writeFileSync(out, JSON.stringify(table, null, 2));
}

module.exports = { ablate, printAblation, FLAGS };
if (require.main === module) main().catch((e) => {
  console.error(e);
  process.exit(1);
});
