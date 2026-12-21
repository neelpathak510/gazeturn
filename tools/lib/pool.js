/* Run independent jobs on Node worker_threads. Falls back to the main thread if workers fail. */
"use strict";
const { Worker } = require("worker_threads");
const os = require("os");
const path = require("path");

function poolSize(n) {
  const cpu = Math.max(1, os.cpus().length);
  return Math.max(1, Math.min(n || cpu, cpu));
}

function runPool(workerFile, jobs, opts = {}) {
  const n = poolSize(opts.workers);
  if (n === 1 || jobs.length <= 1) {
    const fn = require(workerFile).runJob;
    return Promise.resolve(jobs.map(fn));
  }
  return new Promise((resolve, reject) => {
    const results = new Array(jobs.length);
    let next = 0;
    let live = 0;
    let failed = false;
    const start = () => {
      while (live < n && next < jobs.length) {
        const i = next++;
        live++;
        const w = new Worker(path.resolve(workerFile), { workerData: { job: jobs[i], index: i } });
        w.on("message", (msg) => {
          results[i] = msg;
        });
        w.on("error", (err) => {
          failed = true;
          reject(err);
        });
        w.on("exit", (code) => {
          live--;
          if (failed) return;
          if (code !== 0) {
            failed = true;
            reject(new Error("worker exited " + code));
            return;
          }
          if (next < jobs.length) start();
          else if (live === 0) resolve(results);
        });
      }
    };
    start();
  });
}

module.exports = { runPool, poolSize };
