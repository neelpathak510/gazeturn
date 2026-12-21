"use strict";
const { parentPort, workerData } = require("worker_threads");
const { drawScenario } = require("./lib/scenario");
const { rng } = require("./lib/rng");
const { evalSession } = require("./lib/session");
const { evalTrackScenario } = require("./lib/track-sim");

function runJob(job) {
  const r = rng(job.seed);
  const rows = [];
  for (let i = 0; i < job.n; i++) {
    const sc = drawScenario(r, job.seed * 100000 + i, job.noise);
    sc.offRange = (job.cfg.pipeline && job.cfg.pipeline.offRange) || 0.32;
    const read = evalSession(sc, job.cfg);
    const track = evalTrackScenario(sc);
    rows.push({
      seed: sc.seed,
      recall: read.recall,
      falsePerHour: read.falsePerHour,
      medianTiming: read.medianTiming,
      medianGaze: read.medianGaze,
      p90Gaze: read.p90Gaze,
      sameSpot: track.same.medianSpot,
      sameFrame: track.same.medianFrame,
      sameP90: track.same.p90Frame,
      sameTop: track.same.top,
      sameMid: track.same.mid,
      sameBottom: track.same.bottom,
      sameBiasX: track.same.biasX,
      sameBiasY: track.same.biasY,
      postureSpot: track.posture.medianSpot,
      sessionSpot: track.session.medianSpot,
      offTpr: track.off.tpr,
      offFpr: track.off.fpr,
      fps: sc.fps,
      hours: read.hours,
    });
  }
  return rows;
}

if (parentPort) parentPort.postMessage(runJob(workerData.job));
module.exports = { runJob };
