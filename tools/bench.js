#!/usr/bin/env node
/* GazeTurn test bench: replays a recording (from "Record test data") through every tracker and
   scores each on dots it never trained on. Uses the site's own code from js/core.

   Usage:
     node tools/bench.js <capture.zip> [--session2 other.zip] [--no-neural] [--json report.json]

   Tests (never scored on training dots):
     same sitting     train on half of grid1 + pursuit, test on the other half of grid1
     new posture      train on grid1 + pursuit, test on grid2 (sitting back)
     new session      train on recording A, test on recording B from another day
                      (auto re-centre from the first held-out spots, no recalibration)

   Also reports 90th-percentile error, fps, off-screen TPR/FPR, and shadow page-turn
   metrics from the reading phase when those frames exist. */
"use strict";
const fs = require("fs");
const path = require("path");
const GT = require("./lib/load-core");
const median = GT.median;
const mean = GT.mean;

function loadCapture(file) {
  const files = GT.zip.read(new Uint8Array(fs.readFileSync(file)));
  const dec = new TextDecoder();
  const meta = JSON.parse(dec.decode(files.get("meta.json")));
  const frames = JSON.parse(dec.decode(files.get("frames.json")));
  if (meta.kind !== "gazeturn-capture") throw new Error("not a GazeTurn recording");
  return { meta, frames, files, file };
}

function decodeLandmarks(b64, scale) {
  const buf = Buffer.from(b64, "base64");
  const q = new Int16Array(buf.buffer, buf.byteOffset, buf.length / 2);
  const lm = new Array(q.length / 3);
  for (let i = 0; i < lm.length; i++) lm[i] = { x: q[i * 3] / scale, y: q[i * 3 + 1] / scale, z: q[i * 3 + 2] / scale };
  return lm;
}

function prepare(cap) {
  const { meta, frames } = cap;
  const W = meta.camera.w;
  const H = meta.camera.h;
  for (const f of frames) {
    if (!f.ok || !f.lm) continue;
    const lm = decodeLandmarks(f.lm, meta.landmarkScale || 16384);
    const res = {
      faceLandmarks: [lm],
      faceBlendshapes: meta.bsNames && f.bs ? [{ categories: meta.bsNames.map((n, i) => ({ categoryName: n, score: f.bs[i] })) }] : [],
      facialTransformationMatrixes: f.mat ? [{ rows: 4, columns: 4, data: f.mat }] : [],
    };
    const fr = GT.extractFrame(res, W, H);
    if (!fr.ok) continue;
    f.fr = fr;
    f.vec = GT.gazeVector(fr);
    fr.vec = f.vec;
  }
  const opens = frames.filter((f) => f.fr && f.ph === "grid1" && f.st).map((f) => f.fr.open);
  const baseOpen = median(opens);
  for (const f of frames) if (f.fr) f.blink = f.fr.blink >= 0.6 || f.fr.open < 0.4 * baseOpen;
}

async function runNeural(cap, file) {
  const cacheFile = file.replace(/\.zip$/i, "") + ".nn.json";
  if (fs.existsSync(cacheFile)) {
    const c = JSON.parse(fs.readFileSync(cacheFile));
    for (const [i, nn] of Object.entries(c)) cap.frames[+i].nn = nn;
    return { cached: true, n: Object.keys(c).length };
  }
  const tf = require("@tensorflow/tfjs");
  require("@tensorflow/tfjs-backend-wasm");
  await tf.setBackend("wasm");
  await tf.ready();
  const jpeg = require("jpeg-js");
  const dir = path.join(__dirname, "..", "vendor", "blazegaze");
  const mj = JSON.parse(fs.readFileSync(path.join(dir, "model.json")));
  const wb = fs.readFileSync(path.join(dir, "group1-shard1of1.bin"));
  const model = await tf.loadLayersModel(
    tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest[0].weights, weightData: wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength) })
  );
  const P = GT.blazePrep;
  const { meta, frames, files } = cap;
  const W = meta.camera.w;
  const H = meta.camera.h;
  const widths = [];
  for (const f of frames) {
    if (!f.fr || widths.length >= 60) continue;
    const w = P.faceWidthCm(P.landmarks2d(f.fr.lm, W, H));
    if (w > 5 && w < 30) widths.push(w);
  }
  const widthCm = median(widths);
  let z = 60;
  const cache = {};
  const t0 = Date.now();
  let done = 0;
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f.fr || !f.eyes || !f.mat) continue;
    const jp = files.get(f.eyes);
    if (!jp) continue;
    const img = jpeg.decode(jp, { useTArray: true, formatAsRGBA: true });
    const [bx, by] = f.eyesBox;
    const plan = P.eyePatchPlan(P.landmarks2d(f.fr.lm, W, H));
    const patch = P.eyePatch(plan, { data: img.data, width: img.width, height: img.height, x: bx, y: by }, W, H);
    const m = { data: f.mat };
    const origin = P.faceOrigin3D(f.fr.lm, m, W, H, widthCm, z);
    if (!origin.every(Number.isFinite)) continue;
    z = Math.max(20, Math.min(150, origin[2]));
    const head = P.headVector(m);
    const out = tf.tidy(() => {
      const x = tf.tensor(patch, [1, 128, 512, 4], "int32").slice([0, 0, 0, 0], [1, 128, 512, 3]).toFloat().div(255);
      return model.predict([x, tf.tensor2d([head]), tf.tensor2d([origin])]);
    });
    const v = out.dataSync();
    out.dispose();
    f.nn = [v[0], v[1]];
    cache[i] = f.nn;
    if (++done % 200 === 0) process.stderr.write(`  neural ${done} frames (${((Date.now() - t0) / done).toFixed(0)} ms each)\n`);
  }
  fs.writeFileSync(cacheFile, JSON.stringify(cache));
  return { cached: false, n: done, ms: (Date.now() - t0) / Math.max(1, done) };
}

function makeUnits(meta) {
  const c = meta.cmPerPx;
  const vw = meta.viewport.w;
  const vh = meta.viewport.h;
  const D = meta.distanceCm || 50;
  const toDeg = (cm) => (Math.atan2(Math.abs(cm), D) * 180) / Math.PI;
  return {
    weights: [vw * c, vh * c],
    screen: { w: vw, h: vh, cmPerPx: c, distanceCm: D },
    err: (p, t) => toDeg(Math.hypot((p[0] - t[0]) * vw * c, (p[1] - t[1]) * vh * c)),
    dx: (p, t) => Math.sign(p[0] - t[0]) * toDeg((p[0] - t[0]) * vw * c),
    dy: (p, t) => Math.sign(p[1] - t[1]) * toDeg((p[1] - t[1]) * vh * c),
  };
}

const key = (t) => `${t[0].toFixed(3)},${t[1].toFixed(3)}`;

function samples(frames, ph, needNN) {
  return frames.filter((f) => f.ph === ph && f.st && f.tg && f.fr && !f.blink && (!needNN || f.nn));
}

function score(test, predict, U) {
  const rows = [];
  for (const s of test) {
    const p = predict(s);
    if (!p) continue;
    rows.push({ p, t: s.tg });
  }
  const g = GT.metrics.scoreGaze(rows, U.screen);
  return {
    n: g.n,
    frame: g.medianFrame,
    frameMean: mean(rows.map((r) => U.err(r.p, r.t))),
    p90: g.p90Frame,
    p90Spot: g.p90Spot,
    dot: g.medianSpot,
    biasX: g.biasX,
    biasY: g.biasY,
    top: g.top,
    mid: g.mid,
    bottom: g.bottom,
    bottomVsMid: g.bottomVsMid,
  };
}

function vecFor(engine, f) {
  if (engine === "classic") return f.vec;
  if (!f.nn) return null;
  const nv = GT.neuralVector({ nn: f.nn });
  return engine === "neural" ? nv : f.vec.concat(nv);
}

function groupOf(f) {
  if (f.ph === "pursuit") return 1000 + Math.round(f.tg[1] * 20) * 3 + Math.min(2, Math.floor(f.tg[0] * 3));
  return key(f.tg);
}

const METHODS = [
  { name: "classic (site)", engine: "classic" },
  { name: "neural (site)", engine: "neural" },
  { name: "fusion (site)", engine: "fusion" },
];

function fitMethod(m, train, U) {
  const rows = train.filter((f) => vecFor(m.engine, f));
  if (rows.length < 40) return null;
  const fit = (m.fit || GT.fitGaze)(rows.map((f) => vecFor(m.engine, f)), rows.map((f) => f.tg), rows.map(groupOf), { weights: U.weights });
  const ranges = GT.featureRanges(rows.map((f) => f.vec).filter(Boolean));
  const predict = (f) => {
    const v = vecFor(m.engine, f);
    return v ? GT.predict(fit.model, v) : null;
  };
  predict.ranges = ranges;
  predict.fit = fit;
  return predict;
}

function recentrePredict(predict, held) {
  const dx = [];
  const dy = [];
  for (const s of held.slice(0, 40)) {
    const p = predict(s);
    if (!p) continue;
    dx.push(s.tg[0] - p[0]);
    dy.push(s.tg[1] - p[1]);
  }
  const ox = dx.length ? median(dx) : 0;
  const oy = dy.length ? median(dy) : 0;
  const out = (f) => {
    const p = predict(f);
    return p ? [p[0] + ox, p[1] + oy] : null;
  };
  out.ranges = predict.ranges;
  out.offset = { x: ox, y: oy };
  return out;
}

function scoreOffscreen(frames, predict) {
  const rows = [];
  for (const f of frames) {
    if (!f.fr || f.blink || !f.vec) continue;
    const labelledOff = f.ph === "offscreen" || f.off === 1;
    const labelledOn = (f.ph === "grid1" || f.ph === "grid2" || f.ph === "pursuit") && f.st && f.tg;
    if (!labelledOff && !labelledOn) continue;
    const p = predict(f);
    const pipe = new GT.GazePipeline(GT.SHIPPED.pipeline);
    const flagged = pipe.isOffscreen(f.fr, p, predict.ranges);
    rows.push({ off: !!labelledOff, flagged });
  }
  if (!rows.some((r) => r.off)) return { measured: false, reason: "recording has no off-screen phase" };
  return Object.assign({ measured: true }, GT.metrics.scoreOffscreen(rows));
}

function scoreReading(cap, predict, U) {
  const frames = cap.frames.filter((f) => f.ph === "read" && f.fr && !f.blink);
  if (frames.length < 30) return { measured: false, reason: "no reading phase" };
  const reading = cap.meta.reading;
  const lines = reading && reading.lines ? reading.lines : [];
  const pipe = new GT.GazePipeline(Object.assign({}, GT.SHIPPED.pipeline, GT.SHIPPED.filter));
  if (lines.length) {
    pipe.setLines(lines.map((L) => ({ y: (L[1] + L[3]) / 2, x0: L[0], x1: L[2] })));
  }
  const method = "hybrid";
  const run = new GT.ShadowRunner(Object.assign({}, GT.SHIPPED.detector, GT.SHIPPED.endzone), {}, method);
  const nLines = Math.max(1, lines.length);
  let zone = null;
  if (lines.length) {
    const last = lines[lines.length - 1];
    zone = { x0: Math.max(0, last[2] - 0.18), x1: Math.min(1.05, last[2] + 0.06), y0: last[1] - 0.04, y1: last[3] + 0.06, wordX0: last[2] - 0.12 };
  }
  run.setPage(nLines, zone);
  let reachT = null;
  const t0 = frames[0].t;
  for (const f of frames) {
    const raw = predict(f);
    const page = raw
      ? { x: raw[0], y: raw[1] }
      : null;
    const step = pipe.step({
      t: f.t,
      raw: raw || [NaN, NaN],
      valid: !!raw,
      blink: !!f.blink,
      fr: f.fr,
      ranges: predict.ranges,
      page,
    });
    if (zone && step.valid && step.x >= zone.x0 && step.x <= zone.x1 && step.y >= zone.y0 && step.y <= zone.y1 && reachT == null) {
      reachT = f.t - t0;
    }
    run.sample({
      t: f.t - t0,
      x: step.valid ? step.x : 0,
      y: step.valid ? step.y : 0,
      valid: step.valid && !step.off,
      lastLine: step.lastLine,
      lineConf: step.conf,
    });
  }
  const durationS = frames[frames.length - 1].t - t0;
  const ended = reading && reading.ended === "key";
  if (ended) run.manualNext(durationS, nLines, zone);
  const ev = run.result();
  const turns = GT.metrics.scoreTurns(ev, durationS, ended && reachT != null ? [{ manualT: durationS, reachT }] : null);
  return Object.assign({ measured: true, fps: GT.metrics.fpsFromTimes(cap.frames.map((f) => f.t)) }, turns);
}

function evaluate(cap, opts) {
  const { meta, frames } = cap;
  const U = makeUnits(meta);
  const needNN = opts.neural;
  const g1 = samples(frames, "grid1", needNN);
  const pur = samples(frames, "pursuit", needNN);
  const g2 = samples(frames, "grid2", needNN);
  const dots = Array.from(new Set(g1.map((f) => key(f.tg))));
  const half = new Set(dots.filter((_, i) => i % 2 === 0));
  const tests = {
    "same sitting": { train: g1.filter((f) => half.has(key(f.tg))).concat(pur), test: g1.filter((f) => !half.has(key(f.tg))) },
    "new posture": { train: g1.concat(pur), test: g2 },
  };
  const out = [];
  for (const m of METHODS) {
    if (m.engine !== "classic" && !opts.neural) continue;
    const row = { method: m.name };
    for (const [tname, T] of Object.entries(tests)) {
      if (!T.test.length) {
        row[tname] = { measured: false, reason: "no frames" };
        continue;
      }
      const pred = fitMethod(m, T.train, U);
      row[tname] = pred ? Object.assign({ measured: true }, score(T.test, pred, U)) : { measured: false, reason: "fit failed" };
    }
    const predAll = fitMethod(m, g1.concat(pur), U);
    row.offscreen = predAll ? scoreOffscreen(frames, predAll) : { measured: false };
    row.reading = predAll ? scoreReading(cap, predAll, U) : { measured: false };
    out.push(row);
  }
  const fps = GT.metrics.fpsFromTimes(frames.map((f) => f.t));
  return { results: out, counts: { grid1: g1.length, pursuit: pur.length, grid2: g2.length, read: frames.filter((f) => f.ph === "read").length, offscreen: frames.filter((f) => f.ph === "offscreen").length }, fps };
}

function evaluateCross(trainCap, testCap, opts) {
  const U = makeUnits(trainCap.meta);
  const needNN = opts.neural;
  const train = samples(trainCap.frames, "grid1", needNN).concat(samples(trainCap.frames, "pursuit", needNN));
  const test = samples(testCap.frames, "grid1", needNN);
  const out = [];
  for (const m of METHODS) {
    if (m.engine !== "classic" && !opts.neural) continue;
    const pred = fitMethod(m, train, U);
    if (!pred || !test.length) {
      out.push({ method: m.name, "new session": { measured: false, reason: "missing frames" } });
      continue;
    }
    const adapted = recentrePredict(pred, test);
    out.push({ method: m.name, "new session": Object.assign({ measured: true, recentre: adapted.offset }, score(test, adapted, makeUnits(testCap.meta))) });
  }
  return out;
}

function fmt(v) {
  return Number.isFinite(v) ? v.toFixed(2).padStart(5) : "   – ";
}
function sg(v) {
  return Number.isFinite(v) ? ((v >= 0 ? "+" : "") + v.toFixed(1)).padStart(5) : "    –";
}
function pct(v) {
  return Number.isFinite(v) ? (v * 100).toFixed(0) + "%" : "not measured";
}

function printScoreBlock(title, results, keyName) {
  console.log(`\n${title}  (degrees; lower is better)`);
  console.log("  method              per frame  p90   per spot   top   mid  bottom  bot-mid   bias x  bias y");
  for (const r of results) {
    const s = r[keyName];
    if (!s || s.measured === false) {
      console.log(`  ${r.method.padEnd(18)}   not measured${s && s.reason ? " — " + s.reason : ""}`);
      continue;
    }
    console.log(
      `  ${r.method.padEnd(18)}   ${fmt(s.frame)}  ${fmt(s.p90)}   ${fmt(s.dot)}  ${fmt(s.top)} ${fmt(s.mid)} ${fmt(s.bottom)}  ${fmt(s.bottomVsMid)}   ${sg(s.biasX)}  ${sg(s.biasY)}`
    );
  }
}

function printReport(cap, ev, info, cross) {
  const m = cap.meta;
  console.log(`\nRecording ${m.at}  camera ${m.camera.w}×${m.camera.h}  window ${m.viewport.w}×${m.viewport.h}  distance ${Math.round(m.distanceCm)} cm`);
  console.log(`Frames: ${cap.frames.length} (face found in ${cap.frames.filter((x) => x.fr).length}); used: grid1 ${ev.counts.grid1}, pursuit ${ev.counts.pursuit}, grid2 ${ev.counts.grid2}, read ${ev.counts.read}, offscreen ${ev.counts.offscreen}`);
  console.log(`Capture fps: ${Number.isFinite(ev.fps) ? ev.fps.toFixed(1) : "not measured"}`);
  if (info.neural) console.log(`Neural: ${info.neural.cached ? "from cache" : `${info.neural.n} frames at ${info.neural.ms.toFixed(0)} ms`}`);
  printScoreBlock("SAME SITTING (held-out spots)", ev.results, "same sitting");
  printScoreBlock("NEW POSTURE (second grid)", ev.results, "new posture");
  if (cross) printScoreBlock("NEW SESSION (another day, auto re-centre, no recalibration)", cross, "new session");
  else {
    console.log("\nNEW SESSION");
    console.log("  not measured yet — awaiting a second recording from a different day (--session2).");
  }
  console.log("\nOFF-SCREEN");
  for (const r of ev.results) {
    const o = r.offscreen;
    if (!o || !o.measured) console.log(`  ${r.method.padEnd(18)}  not measured${o && o.reason ? " — " + o.reason : ""}`);
    else console.log(`  ${r.method.padEnd(18)}  TPR ${pct(o.tpr)}  FPR ${pct(o.fpr)}  (off ${o.offN}, on ${o.onN})`);
  }
  console.log("\nSHADOW PAGE TURNS (reading phase)");
  for (const r of ev.results) {
    const t = r.reading;
    if (!t || !t.measured) console.log(`  ${r.method.padEnd(18)}  not measured${t && t.reason ? " — " + t.reason : ""}`);
    else {
      console.log(
        `  ${r.method.padEnd(18)}  caught ${pct(t.recall)}  false/h ${Number.isFinite(t.falsePerHour) ? t.falsePerHour.toFixed(1) : "–"}  timing ${Number.isFinite(t.medianTiming) ? t.medianTiming.toFixed(2) + " s" : "–"}`
      );
    }
  }
  console.log("\nbias: + means the gaze lands right of / below the target.");
  console.log("Real-eye numbers above are measured. If a row says not measured, that test was not in the recording.");
}

async function main() {
  const args = process.argv.slice(2);
  const files = args.filter((a) => !a.startsWith("--") && a !== args[args.indexOf("--json") + 1] && a !== args[args.indexOf("--session2") + 1]);
  const file = files[0];
  if (!file) {
    console.error("usage: node tools/bench.js <capture.zip> [--session2 other.zip] [--no-neural] [--json out.json]");
    process.exit(2);
  }
  const cap = loadCapture(file);
  prepare(cap);
  const info = {};
  const neural = !args.includes("--no-neural");
  if (neural) {
    try {
      info.neural = await runNeural(cap, file);
    } catch (e) {
      console.error("Neural model unavailable, scoring classic only:", e.message || e);
    }
  }
  const neuralOk = neural && cap.frames.some((x) => x.nn);
  const ev = evaluate(cap, { neural: neuralOk });
  let cross = null;
  const s2 = args.indexOf("--session2");
  if (s2 >= 0 && args[s2 + 1]) {
    const cap2 = loadCapture(args[s2 + 1]);
    prepare(cap2);
    if (neuralOk) {
      try {
        await runNeural(cap2, args[s2 + 1]);
      } catch {
        /* classic fallback */
      }
    }
    cross = evaluateCross(cap, cap2, { neural: neuralOk && cap2.frames.some((x) => x.nn) });
  }
  printReport(cap, ev, info, cross);
  const j = args.indexOf("--json");
  if (j >= 0 && args[j + 1]) fs.writeFileSync(args[j + 1], JSON.stringify({ meta: cap.meta, ...ev, cross, info }, null, 1));
}

module.exports = { loadCapture, prepare, runNeural, evaluate, evaluateCross, score, makeUnits, METHODS, vecFor, groupOf, samples, scoreOffscreen, scoreReading };
if (require.main === module) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
