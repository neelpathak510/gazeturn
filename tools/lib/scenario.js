/* Draw one Monte Carlo scenario. Every factor in the master brief §7A.1 is varied. */
"use strict";
const { pick, pickInt } = require("./rng");

const DEFAULT_NOISE = {
  sigmaMin: 0.5,
  sigmaMax: 4.0,
  yNoiseMult: 1.6,
  driftMin: 0.5,
  driftMax: 4.0,
  biasMax: 1.8,
  lagMax: 0.12,
  blinkEveryMin: 2.2,
  blinkEveryMax: 5.5,
  glassesBoost: 0.7,
  dimBoost: 0.9,
};

function drawScenario(r, seed, noise = DEFAULT_NOISE) {
  const glasses = r() < 0.22;
  const dim = r() < 0.22;
  let sigma = pick(r, noise.sigmaMin, noise.sigmaMax);
  if (glasses) sigma += noise.glassesBoost * r();
  if (dim) sigma += noise.dimBoost * r();
  sigma = Math.min(4.5, sigma);
  return {
    seed,
    sigmaDeg: sigma,
    yNoiseMult: noise.yNoiseMult * pick(r, 0.9, 1.25),
    driftDeg: pick(r, noise.driftMin, noise.driftMax),
    biasX: pick(r, -noise.biasMax, noise.biasMax),
    biasY: pick(r, -noise.biasMax * 1.3, noise.biasMax * 0.4), // gaze often sits above the target
    lagS: pick(r, 0, noise.lagMax),
    blinkEvery: pick(r, noise.blinkEveryMin, noise.blinkEveryMax),
    blinkDur: pick(r, 0.1, 0.22),
    wpm: pick(r, 140, 320),
    fontPx: pickInt(r, 16, 32),
    linesPerPage: pickInt(r, 12, 26),
    pages: pickInt(r, 6, 10),
    shortLastLine: r() < 0.45,
    pauseProb: pick(r, 0.04, 0.22),
    rereadProb: pick(r, 0.01, 0.08),
    glanceProb: pick(r, 0.1, 0.45),
    offscreenProb: pick(r, 0.04, 0.18),
    postureShift: r() < 0.35,
    glasses,
    dim,
    lingerLast: r() < 0.55 ? pick(r, 0.45, 1.1) : 0,
    fps: pick(r, 24, 30),
    distCm: pick(r, 42, 62),
    colCm: pick(r, 13.5, 16.5),
    pageCm: pick(r, 15, 18),
  };
}

module.exports = { drawScenario, DEFAULT_NOISE };
