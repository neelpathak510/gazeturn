/* Compact CMA-ES (Hansen) for bounded parameter search. No dependencies. */
"use strict";
const { gauss } = require("./lib/rng");

function cmaes(fn, x0, opts = {}) {
  const n = x0.length;
  const lambda = opts.lambda || 4 + Math.floor(3 * Math.log(n));
  const mu = Math.floor(lambda / 2);
  const weights = [];
  for (let i = 0; i < mu; i++) weights.push(Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const mueff = 1 / weights.reduce((a, w) => a + w * w, 0);
  const cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n);
  const cs = (mueff + 2) / (n + mueff + 5);
  const c1 = 2 / ((n + 1.3) ** 2 + mueff);
  const cmu = Math.min(1 - c1, (2 * (mueff - 2 + 1 / mueff)) / ((n + 2) ** 2 + mueff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((mueff - 1) / (n + 1)) - 1) + cs;
  const chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));
  let xmean = x0.slice();
  let sigma = opts.sigma || 0.25;
  let pc = new Array(n).fill(0);
  let ps = new Array(n).fill(0);
  let C = Array.from({ length: n }, (_, i) => {
    const row = new Array(n).fill(0);
    row[i] = 1;
    return row;
  });
  const lo = opts.lo || x0.map(() => 0);
  const hi = opts.hi || x0.map(() => 1);
  const rand = opts.rand;
  const history = [];
  let best = { x: x0.slice(), f: fn(x0) };
  const gens = opts.gens || 12;
  for (let g = 0; g < gens; g++) {
    const pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: n }, () => gauss(rand));
      // C is kept diagonal-ish; use sqrt of diagonal as a cheap factor (sep-CMA).
      const x = xmean.map((m, i) => {
        const v = m + sigma * Math.sqrt(Math.max(C[i][i], 1e-8)) * z[i];
        return Math.min(hi[i], Math.max(lo[i], v));
      });
      const f = fn(x);
      pop.push({ x, f, z });
      if (f < best.f) best = { x: x.slice(), f };
    }
    pop.sort((a, b) => a.f - b.f);
    const old = xmean.slice();
    xmean = new Array(n).fill(0);
    for (let i = 0; i < mu; i++) for (let j = 0; j < n; j++) xmean[j] += weights[i] * pop[i].x[j];
    for (let j = 0; j < n; j++) ps[j] = (1 - cs) * ps[j] + Math.sqrt(cs * (2 - cs) * mueff) * (xmean[j] - old[j]) / sigma;
    const psNorm = Math.hypot(...ps);
    const hsig = psNorm / Math.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chiN < 1.4 + 2 / (n + 1) ? 1 : 0;
    for (let j = 0; j < n; j++) pc[j] = (1 - cc) * pc[j] + hsig * Math.sqrt(cc * (2 - cc) * mueff) * (xmean[j] - old[j]) / sigma;
    for (let i = 0; i < n; i++) {
      C[i][i] = (1 - c1 - cmu) * C[i][i] + c1 * pc[i] * pc[i];
      for (let k = 0; k < mu; k++) C[i][i] += cmu * weights[k] * pop[k].z[i] * pop[k].z[i] * C[i][i];
    }
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    history.push({ gen: g, best: best.f, sigma });
    if (opts.onGen) opts.onGen(history[history.length - 1], best);
    if (sigma < 1e-4) break;
  }
  return { best, history };
}

module.exports = { cmaes };
