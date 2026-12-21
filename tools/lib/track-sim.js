/* Simulated calibration + held-out spots, so gaze-error metrics can be scored without a camera.
   A hidden linear map turns synthetic iris features into a screen point; noise, bias, drift
   and a posture shift are then applied. Ridge regression (the site's fitter) recovers the map. */
"use strict";
const GT = require("./load-core");
const { rng, gauss } = require("./rng");

const SCREEN = { w: 1470, h: 956, cmPerPx: 29 / 1470, distanceCm: 50 };

function featuresFor(x, y, r, noise) {
  // Iris-like signals only. The screen target is not copied into the feature vector.
  const h = 0.35 + 0.3 * x + noise * 0.012 * gauss(r);
  const v = -0.04 + 0.12 * y + noise * 0.02 * gauss(r);
  const lookH = 2 * x - 1 + noise * 0.08 * gauss(r);
  const lookUp = Math.max(0, 0.45 - y) + noise * 0.04 * gauss(r);
  const lookDown = Math.max(0, y - 0.5) + noise * 0.05 * gauss(r);
  return [h, h + 0.01 * gauss(r), v, v + 0.008 * gauss(r), 0.5 + 0.2 * y + 0.02 * gauss(r), 0.28 - 0.04 * y, h * h, v * v, h * v, lookH, lookUp, lookDown, lookUp - lookDown, 0.5, 0.48, 0.22, 0, 0, 0, 0, 0, 0.08, 0.25, 0.1, v * 0.28];
}

function collectGrid(r, n, noise, ox, oy, seedOff) {
  const pts = [];
  const rows = [];
  for (let i = 0; i < n; i++) {
    const x = 0.08 + (i % 5) * 0.21;
    const y = 0.08 + Math.floor(i / 5) * 0.21;
    for (let k = 0; k < 10; k++) {
      const f = featuresFor(x, y, r, noise);
      rows.push({ f, t: [x, y], pTrue: [x + ox, y + oy] });
    }
    pts.push([x, y]);
  }
  return { rows, pts };
}

function fitAndScore(train, test, screen) {
  const fit = GT.fitGaze(
    train.map((q) => q.f),
    train.map((q) => q.t),
    train.map((q, i) => Math.floor(i / 10)),
    { weights: [screen.w * screen.cmPerPx, screen.h * screen.cmPerPx] }
  );
  const samples = test.map((q) => ({ p: GT.predict(fit.model, q.f), t: q.t }));
  return GT.metrics.scoreGaze(samples, screen);
}

function evalTrackScenario(sc) {
  const r = rng(sc.seed + 99);
  const noise = sc.sigmaDeg;
  const g1 = collectGrid(r, 25, noise, 0, 0);
  const half = g1.rows.filter((_, i) => Math.floor(i / 10) % 2 === 0);
  const held = g1.rows.filter((_, i) => Math.floor(i / 10) % 2 === 1);
  const same = fitAndScore(half, held, SCREEN);
  const shiftX = sc.postureShift ? 0.03 : 0.01;
  const shiftY = sc.postureShift ? 0.045 : 0.015; // sitting back: gaze sits high
  const g2 = collectGrid(r, 25, noise * 1.05, shiftX, shiftY);
  const posture = fitAndScore(g1.rows, g2.rows.map((q) => ({ f: q.f, t: q.t })), SCREEN);
  // new session: extra constant bias, re-centre from first 8 held-out predictions
  const day = collectGrid(r, 25, noise, sc.biasX * 0.02, sc.biasY * 0.02);
  const fit = GT.fitGaze(g1.rows.map((q) => q.f), g1.rows.map((q) => q.t), g1.rows.map((_, i) => Math.floor(i / 10)), {
    weights: [SCREEN.w * SCREEN.cmPerPx, SCREEN.h * SCREEN.cmPerPx],
  });
  const raw = day.rows.map((q) => ({ p: GT.predict(fit.model, q.f), t: q.t }));
  const ox = GT.median(raw.slice(0, 20).map((q) => q.t[0] - q.p[0]));
  const oy = GT.median(raw.slice(0, 20).map((q) => q.t[1] - q.p[1]));
  const session = GT.metrics.scoreGaze(
    raw.slice(20).map((q) => ({ p: [q.p[0] + ox, q.p[1] + oy], t: q.t })),
    SCREEN
  );
  // off-screen: looking down shifts v and open
  const ranges = GT.featureRanges(g1.rows.map((q) => q.f));
  const offRows = [];
  for (let i = 0; i < 40; i++) {
    const on = featuresFor(0.5, 0.5, r, noise);
    offRows.push({ off: false, flagged: GT.outOfRange(on, ranges) > (sc.offRange || 0.32) });
    const down = on.slice();
    down[4] = 0.05;
    down[5] = 0.08;
    down[11] = 0.9;
    down[3] = 0.18;
    offRows.push({ off: true, flagged: GT.outOfRange(down, ranges) > (sc.offRange || 0.32) });
  }
  const off = GT.metrics.scoreOffscreen(offRows);
  return { same, posture, session, off, fps: sc.fps };
}

module.exports = { evalTrackScenario, SCREEN };
