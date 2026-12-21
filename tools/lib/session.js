/* One simulated reading session, scored with the site's detector, filter and pipeline. */
"use strict";
const GT = require("./load-core");
const { rng, gauss } = require("./rng");

function degToPageX(d, o) {
  return (Math.tan((d * Math.PI) / 180) * o.distCm) / o.colCm;
}
function degToPageY(d, o) {
  return (Math.tan((d * Math.PI) / 180) * o.distCm) / o.pageCm;
}

function zoneFor(info, accDeg, degX, degY, scale) {
  const em = 22 / 682;
  const lh = info.lineH;
  const word = { x0: Math.max(0, info.lastLineEnd - 3 * em), x1: info.lastLineEnd };
  const mx = Math.min(Math.max(degX(accDeg) * (scale || 1), 0.5 * em), 3 * em * (scale || 1));
  const my = Math.min(Math.max(degY(accDeg) * 1.5 * (scale || 1), 1.5 * lh), 4 * lh);
  const top = info.lastLineY - lh / 2;
  const bot = info.lastLineY + lh / 2;
  return { x0: word.x0 - mx, x1: word.x1 + 2 * mx + em, y0: top - my, y1: bot + my, wordX0: word.x0 };
}

function simulateReading(sc) {
  const r = rng(sc.seed);
  const o = sc;
  const lineY = (l, n) => 0.02 + ((l + 0.5) / n) * 0.96;
  const fix = [];
  const manual = [];
  const pageInfo = [];
  const reach = [];
  let t = 0.4;
  const add = (x, y, dur, kind) => {
    fix.push({ x, y, t0: t, t1: t + dur, kind: kind || "read" });
    t += dur + 0.03;
  };
  const charPerS = (o.wpm * 5) / 60;
  for (let p = 0; p < o.pages; p++) {
    const N = o.linesPerPage;
    const glanceLine = r() < o.glanceProb ? Math.floor(N * (0.3 + 0.4 * r())) : -1;
    let lastEnd = 0.9;
    for (let l = 0; l < N; l++) {
      const y = lineY(l, N);
      const short = l === N - 1 ? o.shortLastLine || r() < 0.2 : r() < 0.18;
      const xEnd = short ? 0.18 + r() * 0.62 : 0.86 + r() * 0.12;
      if (l === N - 1) lastEnd = xEnd;
      let x = 0.02 + r() * 0.05;
      const step = Math.max(0.05, 0.9 / Math.max(8, charPerS * 0.22));
      while (x < xEnd) {
        add(Math.min(x, xEnd - 0.02), y, 0.16 + r() * 0.12);
        if (r() < 0.07) add(Math.max(0.02, x - 0.08 - r() * 0.08), y, 0.18);
        x += step * (0.7 + r() * 0.6);
      }
      if (l < N - 1 && r() < o.pauseProb) add(xEnd - 0.03, y, 0.45 + r() * 0.7, "pause");
      if (l > 3 && r() < o.rereadProb) {
        const back = 1 + Math.floor(r() * 3);
        add(0.2 + r() * 0.5, lineY(Math.max(0, l - back), N), 0.45 + r() * 0.5, "reread");
      }
      if (l === glanceLine) add(0.3 + r() * 0.4, 0.03 + r() * 0.05, 0.6 + r() * 0.7, "glance");
      if (r() < o.offscreenProb * 0.15) add(0.5, 1.18, 0.35 + r() * 0.4, "off");
    }
    if (o.lingerLast > 0) add(lastEnd - 0.04, lineY(N - 1, N), o.lingerLast, "last");
    reach.push(t);
    manual.push(t + 0.12 + r() * 0.22);
    pageInfo.push({ lastLineEnd: lastEnd, lastLineY: lineY(N - 1, N), lineH: 0.96 / N, lines: N });
    t += 0.35;
    if (o.postureShift && p === Math.floor(o.pages / 2)) t += 0.8;
  }
  for (let x = 0.03; x < 0.55; x += 0.1) add(x, 0.04, 0.22);
  const tEnd = t + 0.8;

  const samples = [];
  let fi = 0;
  let bx = o.biasX;
  let by = o.biasY;
  let nextBlink = 1.5 + r() * o.blinkEvery;
  let blinkEnd = -1;
  const lagN = Math.max(0, Math.round(o.lagS * o.fps));
  const rawBuf = [];
  for (let k = 0; k * (1 / o.fps) < tEnd; k++) {
    const ts = k / o.fps;
    while (fi < fix.length - 1 && fix[fi + 1].t0 <= ts) fi++;
    const f = fix[fi];
    bx = Math.max(-o.driftDeg, Math.min(o.driftDeg, bx + gauss(r) * 0.04));
    by = Math.max(-o.driftDeg * o.yNoiseMult, Math.min(o.driftDeg * o.yNoiseMult, by + gauss(r) * 0.04 * o.yNoiseMult));
    if (o.postureShift && ts > tEnd * 0.5) {
      bx += 0.002;
      by += 0.003;
    }
    if (ts >= nextBlink) {
      blinkEnd = ts + o.blinkDur;
      nextBlink = ts + o.blinkEvery * (0.7 + r() * 0.6);
    }
    const off = f.kind === "off";
    const valid = ts > blinkEnd && !off;
    const x = f.x + degToPageX(bx + o.sigmaDeg * gauss(r), o);
    const y = f.y + degToPageY(by + o.sigmaDeg * o.yNoiseMult * gauss(r), o);
    rawBuf.push({ t: ts, x, y, valid, off, kind: f.kind, trueX: f.x, trueY: f.y });
  }
  for (let i = 0; i < rawBuf.length; i++) {
    const src = rawBuf[Math.max(0, i - lagN)];
    samples.push({ t: rawBuf[i].t, x: src.x, y: src.y, valid: src.valid, off: src.off, trueX: rawBuf[i].trueX, trueY: rawBuf[i].trueY });
  }
  return { samples, manual, pageInfo, reach, linesPerPage: o.linesPerPage, pages: o.pages, tEnd, degX: (d) => degToPageX(d, o), degY: (d) => degToPageY(d, o) };
}

function applyFilter(samples, cfg) {
  const pipeOn = cfg.pipeline && (cfg.pipeline.adaptiveSmooth || cfg.pipeline.outlierReject || cfg.pipeline.hmmDecode);
  if (pipeOn) {
    const pipe = new GT.GazePipeline(Object.assign({}, cfg.filter, cfg.pipeline, { hmm: cfg.hmm, pageSpace: true }));
    return { pipe, samples };
  }
  const fx = new GT.OneEuroFilter(cfg.filter || { minCutoff: 1, beta: 2.5 });
  const fy = new GT.OneEuroFilter(cfg.filter || { minCutoff: 1, beta: 2.5 });
  return {
    filter(s) {
      if (!s.valid) return s;
      const x = (fx.filter(0.25 + s.x * 0.5, s.t) - 0.25) / 0.5;
      const y = (fy.filter(0.06 + s.y * 0.88, s.t) - 0.06) / 0.88;
      return Object.assign({}, s, { x, y });
    },
  };
}

function evalSession(sc, cfg) {
  const sim = simulateReading(sc);
  const method = cfg.method || "hybrid";
  const params = Object.assign({}, cfg.detector, cfg.endzone, { useLayout: true });
  const acc = (Math.abs(sc.biasY) + sc.sigmaDeg) * 0.8 + 0.6;
  const zone = (i) => (sim.pageInfo[i] ? zoneFor(sim.pageInfo[i], acc, sim.degX, sim.degY, (cfg.endzone && cfg.endzone.zoneScale) || 1) : null);
  const run = new GT.ShadowRunner(params, {}, method);
  run.setPage(sim.pageInfo[0].lines, zone(0));
  const helper = applyFilter(sim.samples, cfg);
  const pipe = helper.pipe;
  if (pipe) {
    const n = sim.pageInfo[0].lines;
    pipe.setLines(Array.from({ length: n }, (_, l) => ({ y: 0.02 + ((l + 0.5) / n) * 0.96, x0: 0.02, x1: 0.95 })));
  }
  let mi = 0;
  let ox = 0, oy = 0;
  const hist = [];
  const recentre = cfg.recentre !== false;
  const gain = cfg.driftGain ?? 0.5;
  const lastWordTimes = [];
  const gazeErr = [];
  const offRows = [];
  const correct = (t0, t1, tx, ty, xq) => {
    const xs = [], ys = [];
    for (const h of hist) if (h.t >= t0 && h.t <= t1) {
      xs.push(h.x);
      ys.push(h.y);
    }
    if (xs.length < 4) return;
    const ex = tx - GT.quantile(xs, xq);
    const ey = ty - GT.median(ys);
    if (Math.abs(ex) > 0.15 || Math.abs(ey) > 0.15) return;
    ox += gain * ex;
    oy += gain * ey;
  };
  const pendingStarts = [];
  for (const raw of sim.samples) {
    while (mi < sim.manual.length && sim.manual[mi] <= raw.t) {
      const M = sim.manual[mi];
      if (recentre) {
        const info = sim.pageInfo[mi];
        correct(M - 0.6, M - 0.15, info.lastLineEnd - 0.04, info.lastLineY, 0.5);
        pendingStarts.push({ t: M + 0.95, from: M + 0.35, x: 0.05, y: 0.02 + 0.5 / sim.pageInfo[mi].lines * 0.96 });
      }
      lastWordTimes.push({ manualT: M, reachT: sim.reach[mi] });
      const nextLines = sim.pageInfo[mi + 1] ? sim.pageInfo[mi + 1].lines : sim.pageInfo[mi].lines;
      run.manualNext(M, nextLines, zone(mi + 1));
      if (pipe && sim.pageInfo[mi + 1]) {
        const n = sim.pageInfo[mi + 1].lines;
        pipe.setLines(Array.from({ length: n }, (_, l) => ({ y: 0.02 + ((l + 0.5) / n) * 0.96, x0: 0.02, x1: 0.95 })));
      }
      mi++;
    }
    while (pendingStarts.length && pendingStarts[0].t <= raw.t) {
      const ps = pendingStarts.shift();
      correct(ps.from, ps.t, ps.x, ps.y, 0.15);
    }
    let s = Object.assign({}, raw, { x: raw.x + ox, y: raw.y + oy });
    let lastLine, lineConf;
    if (pipe) {
      const step = pipe.step({
        t: s.t,
        raw: [s.x, s.y],
        valid: s.valid,
        blink: !s.valid && !s.off,
        page: { x: s.x, y: s.y },
      });
      s.valid = step.valid && !step.off;
      if (step.valid) {
        s.x = step.x;
        s.y = step.y;
      }
      lastLine = step.lastLine;
      lineConf = step.conf;
      offRows.push({ off: !!raw.off, flagged: !!step.off || !raw.valid && raw.off });
    } else if (helper.filter) {
      s = helper.filter(s);
      offRows.push({ off: !!raw.off, flagged: !!raw.off });
    }
    if (s.valid) {
      hist.push({ t: s.t, x: s.x, y: s.y });
      if (hist.length > 120) hist.shift();
      const dx = (s.x - raw.trueX) * sc.colCm;
      const dy = (s.y - raw.trueY) * sc.pageCm;
      gazeErr.push((Math.atan2(Math.hypot(dx, dy), sc.distCm) * 180) / Math.PI);
    }
    run.sample({ t: s.t, x: s.x, y: s.y, valid: s.valid, lastLine, lineConf });
  }
  const ev = run.result();
  const turns = GT.metrics.scoreTurns(ev, sim.tEnd, lastWordTimes);
  const thirds = { top: [], mid: [], bot: [] };
  // thirds from true y of valid samples already folded into gazeErr; compute from samples again cheaply
  return {
    seed: sc.seed,
    recall: turns.recall,
    falsePerHour: turns.falsePerHour,
    falseTurns: turns.falseTurns,
    hits: turns.hits,
    misses: turns.misses,
    medianTiming: turns.medianTiming,
    medianGaze: GT.median(gazeErr),
    p90Gaze: GT.quantile(gazeErr, 0.9),
    offTpr: GT.metrics.scoreOffscreen(offRows).tpr,
    offFpr: GT.metrics.scoreOffscreen(offRows).fpr,
    hours: turns.hours,
    fps: sc.fps,
    lingerLast: sc.lingerLast,
    sigmaDeg: sc.sigmaDeg,
  };
}

function objective(row) {
  // Lower is better. False turns dominate, then missed turns, then gaze error, then timing.
  const rec = Number.isFinite(row.recall) ? row.recall : 0;
  const fp = Number.isFinite(row.falsePerHour) ? row.falsePerHour : 20;
  const gaze = Number.isFinite(row.medianGaze) ? row.medianGaze : 8;
  const timing = Number.isFinite(row.medianTiming) ? Math.abs(row.medianTiming) : 3;
  return 40 * fp + 18 * (1 - rec) + 1.2 * gaze + 0.8 * timing;
}

module.exports = { simulateReading, evalSession, objective, zoneFor };
