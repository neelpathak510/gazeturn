/* Load the same js/core files the browser loads. */
"use strict";
const path = require("path");
const SITE = path.join(__dirname, "..", "..", "js");
const FILES = [
  "core/stats.js",
  "core/onefilter.js",
  "core/ridge.js",
  "core/features.js",
  "core/detector.js",
  "core/blazeprep.js",
  "core/metrics.js",
  "core/hmm.js",
  "core/pipeline.js",
  "core/config.js",
  "zip.js",
];
for (const f of FILES) require(path.join(SITE, f));
module.exports = globalThis.GT;
