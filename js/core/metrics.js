/* Section 6 measurement helpers. Shared by the offline bench, the Monte Carlo suite,
   and the unit tests. Every accuracy number is in degrees of visual angle. */
(function (root) {
  "use strict";
  const GT = (root.GT = root.GT || {});

  function cmToDeg(cm, distCm) {
    return (Math.atan2(Math.abs(cm), distCm) * 180) / Math.PI;
  }

  /** Viewport-normalized delta → degrees. screen: {w, h, cmPerPx, distanceCm}. */
  function normDeltaToDeg(dx, dy, screen) {
    const c = screen.cmPerPx;
    const D = screen.distanceCm;
    return cmToDeg(Math.hypot(dx * screen.w * c, dy * screen.h * c), D);
  }

  function signedDeg(deltaNorm, axisCm, distCm) {
    const cm = deltaNorm * axisCm;
    const mag = cmToDeg(cm, distCm);
    return cm < 0 ? -mag : mag;
  }

  /**
   * Score predicted vs target points.
   * samples: [{p:[x,y], t:[x,y]}] in 0–1 viewport units.
   * Returns the Section 6 gaze metrics.
   */
  function scoreGaze(samples, screen) {
    const perFrame = [];
    const dxs = [];
    const dys = [];
    const bands = [[], [], []];
    const bySpot = new Map();
    const wcm = screen.w * screen.cmPerPx;
    const hcm = screen.h * screen.cmPerPx;
    const D = screen.distanceCm;
    for (const s of samples) {
      if (!s || !s.p || !s.t) continue;
      const e = normDeltaToDeg(s.p[0] - s.t[0], s.p[1] - s.t[1], screen);
      perFrame.push(e);
      dxs.push(signedDeg(s.p[0] - s.t[0], wcm, D));
      dys.push(signedDeg(s.p[1] - s.t[1], hcm, D));
      bands[Math.min(2, Math.floor(s.t[1] * 3))].push(e);
      const k = s.t[0].toFixed(3) + "," + s.t[1].toFixed(3);
      if (!bySpot.has(k)) bySpot.set(k, { t: s.t, ps: [] });
      bySpot.get(k).ps.push(s.p);
    }
    const perSpot = [];
    for (const d of bySpot.values()) {
      if (d.ps.length < 3) continue;
      const mx = GT.median(d.ps.map((p) => p[0]));
      const my = GT.median(d.ps.map((p) => p[1]));
      perSpot.push(normDeltaToDeg(mx - d.t[0], my - d.t[1], screen));
    }
    return {
      n: perFrame.length,
      spots: perSpot.length,
      medianFrame: GT.median(perFrame),
      medianSpot: GT.median(perSpot),
      p90Frame: GT.quantile(perFrame, 0.9),
      p90Spot: GT.quantile(perSpot, 0.9),
      top: GT.median(bands[0]),
      mid: GT.median(bands[1]),
      bottom: GT.median(bands[2]),
      biasX: GT.median(dxs),
      biasY: GT.median(dys),
      bottomVsMid: Number.isFinite(GT.median(bands[2])) && Number.isFinite(GT.median(bands[1]))
        ? GT.median(bands[2]) - GT.median(bands[1])
        : NaN,
    };
  }

  /** Off-screen detector: TPR = share of off-screen frames flagged; FPR = share of on-screen frames flagged. */
  function scoreOffscreen(rows) {
    let off = 0, offHit = 0, on = 0, onHit = 0;
    for (const r of rows) {
      if (r.off) {
        off++;
        if (r.flagged) offHit++;
      } else {
        on++;
        if (r.flagged) onHit++;
      }
    }
    return {
      offN: off,
      onN: on,
      tpr: off ? offHit / off : NaN,
      fpr: on ? onHit / on : NaN,
    };
  }

  /** Frames per second from timestamps in seconds. */
  function fpsFromTimes(times) {
    if (!times || times.length < 2) return NaN;
    const dt = times[times.length - 1] - times[0];
    return dt > 0 ? (times.length - 1) / dt : NaN;
  }

  /**
   * Page-turn metrics from a shadow evaluation.
   * evalResult: {hits, misses, falseTurns}; lastWordTimes: [{manualT, reachT}] optional.
   */
  function scoreTurns(evalResult, durationS, lastWordTimes) {
    const hits = (evalResult.hits || []).length;
    const misses = (evalResult.misses || []).length;
    const falses = (evalResult.falseTurns || []).length;
    const hours = Math.max(durationS || 0, 1) / 3600;
    const offsets = (evalResult.hits || []).map((h) => h.offset);
    let timing = GT.median(offsets);
    if (lastWordTimes && lastWordTimes.length) {
      const dts = [];
      for (const h of evalResult.hits || []) {
        const row = lastWordTimes.find((x) => Math.abs(x.manualT - h.manualT) < 1e-6);
        if (row && Number.isFinite(row.reachT)) dts.push(h.predT - row.reachT);
      }
      if (dts.length) timing = GT.median(dts);
    }
    return {
      hits,
      misses,
      falseTurns: falses,
      recall: hits + misses ? hits / (hits + misses) : NaN,
      falsePerHour: falses / hours,
      medianTiming: timing,
      hours,
    };
  }

  /** Median and worst 5% (higher-is-worse or lower-is-worse) of a list of numbers. */
  function distSummary(values, worse) {
    const v = values.filter(Number.isFinite);
    if (!v.length) return { n: 0, median: NaN, worst5: NaN };
    const sorted = v.slice().sort((a, b) => a - b);
    const median = GT.median(sorted);
    const worst5 = worse === "low" ? GT.quantile(sorted, 0.05) : GT.quantile(sorted, 0.95);
    return { n: v.length, median, worst5, mean: GT.mean(v) };
  }

  GT.metrics = { cmToDeg, normDeltaToDeg, signedDeg, scoreGaze, scoreOffscreen, fpsFromTimes, scoreTurns, distSummary };
  if (typeof module !== "undefined" && module.exports) module.exports = GT.metrics;
})(typeof window !== "undefined" ? window : globalThis);
