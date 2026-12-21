/* Shared gaze pipeline: outlier rejection, fixation/saccade smoothing, off-screen
   rejection, optional HMM line decode, and continuous drift correction.
   The browser app and the Node tools both call this, so a bench number is what the site does. */
(function (root) {
  "use strict";
  const GT = (root.GT = root.GT || {});

  const PIPELINE_DEFAULTS = {
    adaptiveSmooth: true,
    outlierReject: true,
    offscreenRobust: true,
    hmmDecode: true,
    lineDrift: true,
    fusionPerRegion: true,
    outlierDeg: 6,
    offRange: 0.35,
    offMargin: 0.08,
    lookDownOpen: 0.55,
    lookDownScore: 0.45,
    driftGain: 0.35,
    saccadeSpeed: 1.8, // viewport units per second
    fixCutoff: 0.7,
    sacCutoff: 2.4,
    fixBeta: 1.2,
    sacBeta: 4.0,
  };

  function dist(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
  }

  class GazePipeline {
    constructor(opts = {}) {
      this.p = Object.assign({}, PIPELINE_DEFAULTS, opts.filter || {}, opts);
      this.hmm = new GT.LineHMM(opts.hmm);
      this.reset();
    }

    setParams(opts) {
      Object.assign(this.p, opts || {});
      if (opts && opts.hmm) this.hmm.setParams(opts.hmm);
      this._makeFilters();
    }

    reset() {
      this.hist = [];
      this.lastGood = null;
      this.offCount = 0;
      this.onCount = 0;
      this.offset = { x: 0, y: 0 };
      this.scale = { x: 0, y: 0 };
      this.speed = 0;
      this.fixating = true;
      this._makeFilters();
    }

    _makeFilters() {
      const f = this.p;
      const ox = f.adaptiveSmooth ? f.fixCutoff : f.minCutoff ?? 1;
      const oy = ox;
      const bx = f.adaptiveSmooth ? f.fixBeta : f.beta ?? 2.5;
      this.fx = new GT.OneEuroFilter({ minCutoff: ox, beta: bx, dCutoff: f.dCutoff ?? 1 });
      this.fy = new GT.OneEuroFilter({ minCutoff: oy, beta: bx, dCutoff: f.dCutoff ?? 1 });
    }

    setLines(lines) {
      this.hmm.reset(lines || []);
    }

    applyCorrection(p) {
      return [p[0] + this.offset.x + this.scale.x * (p[0] - 0.5), p[1] + this.offset.y + this.scale.y * (p[1] - 0.5)];
    }

    /**
     * Decide whether this frame is off-screen.
     * fr: extractFrame result; raw: predicted [x,y] in viewport units; ranges: calibration ranges.
     */
    isOffscreen(fr, raw, ranges) {
      const p = this.p;
      if (!raw || !Number.isFinite(raw[0]) || !Number.isFinite(raw[1])) return true;
      // Viewport: a little past the screen edge. Page space: only a look well below the
      // last line (keyboard / desk). Ordinary last-line noise must not count as off-screen.
      if (p.pageSpace) {
        if (raw[1] > 1.12 || raw[1] < -0.2 || raw[0] < -0.25 || raw[0] > 1.25) return true;
      } else if (raw[0] < -p.offMargin || raw[0] > 1 + p.offMargin || raw[1] < -p.offMargin || raw[1] > 1 + p.offMargin) {
        return true;
      }
      if (fr && fr.ok && ranges) {
        const vec = fr.vec || (fr.head && fr.eyes ? GT.gazeVector(fr) : null);
        if (vec) {
          const oor = GT.outOfRange(vec, ranges);
          if (oor > p.offRange) return true;
        }
      }
      if (p.offscreenRobust && fr && fr.ok) {
        const g = (k) => (fr.bs && fr.bs[k]) || 0;
        const lookDown = (g("eyeLookDownLeft") + g("eyeLookDownRight")) / 2;
        const open = fr.open;
        // Keyboard / desk: lids drop and the eyes look down, even if iris features stay inside range.
        if (lookDown >= p.lookDownScore && open < p.lookDownOpen * (fr.open || 1) + 0.05 && raw[1] > 0.92) return true;
        if (lookDown >= p.lookDownScore + 0.15 && raw[1] > 1.0) return true;
      }
      return false;
    }

    /** Median of the last few raw points; drops a single wild jump. */
    rejectOutlier(raw, t) {
      if (!this.p.outlierReject) return raw;
      this.hist.push({ t, p: raw.slice() });
      while (this.hist.length && this.hist[0].t < t - 0.2) this.hist.shift();
      if (this.hist.length < 3) return raw;
      const xs = this.hist.map((h) => h.p[0]);
      const ys = this.hist.map((h) => h.p[1]);
      const med = [GT.median(xs), GT.median(ys)];
      const jump = dist(raw, med);
      // A single wild frame is pulled back to the recent median. A real saccade
      // (line return) stays off the median for several frames, so it is kept.
      const prev = this.hist.length >= 2 ? this.hist[this.hist.length - 2].p : null;
      const isolated = prev && dist(prev, med) < 0.06;
      if (jump > 0.12 && isolated) return med;
      return raw;
    }

    _tuneFilter(raw, t) {
      if (!this.p.adaptiveSmooth || !this.lastGood) return;
      const dt = this._lastT ? Math.max(1 / 120, t - this._lastT) : 1 / 30;
      this.speed = dist(raw, this.lastGood) / dt;
      const sac = this.speed >= this.p.saccadeSpeed;
      this.fixating = !sac;
      const cut = sac ? this.p.sacCutoff : this.p.fixCutoff;
      const beta = sac ? this.p.sacBeta : this.p.fixBeta;
      this.fx.minCutoff = cut;
      this.fy.minCutoff = cut;
      this.fx.beta = beta;
      this.fy.beta = beta;
    }

    /**
     * One frame.
     * input: {t, raw:[x,y], valid, blink, fr, ranges, page:{x,y} optional}
     * returns {t, x, y, rx, ry, valid, off, line, conf, fixating}
     */
    step(input) {
      const t = input.t;
      const out = { t, valid: false, off: false, x: NaN, y: NaN, rx: NaN, ry: NaN, line: null, conf: 0, fixating: this.fixating };
      if (!input.valid || input.blink || !input.raw) {
        if (this.lastGood) {
          out.x = this.lastGood[0];
          out.y = this.lastGood[1];
        }
        return out;
      }
      let raw = this.applyCorrection(input.raw);
      raw = this.rejectOutlier(raw, t);
      out.rx = raw[0];
      out.ry = raw[1];
      const off = this.isOffscreen(input.fr, raw, input.ranges);
      if (off) {
        this.offCount++;
        this.onCount = 0;
        out.off = this.offCount >= 2;
        if (this.lastGood) {
          out.x = this.lastGood[0];
          out.y = this.lastGood[1];
        }
        this._lastT = t;
        return out;
      }
      this.onCount++;
      if (this.offCount && this.onCount < 2) {
        out.off = true;
        if (this.lastGood) {
          out.x = this.lastGood[0];
          out.y = this.lastGood[1];
        }
        this._lastT = t;
        return out;
      }
      this.offCount = 0;
      this._tuneFilter(raw, t);
      const x = this.fx.filter(raw[0], t);
      const y = this.fy.filter(raw[1], t);
      this.lastGood = [x, y];
      this._lastT = t;
      out.x = x;
      out.y = y;
      out.valid = true;
      out.fixating = this.fixating;
      if (this.p.hmmDecode && input.page && this.hmm.n) {
        const dec = this.hmm.update({ x: input.page.x, y: input.page.y, valid: true });
        if (dec) {
          out.line = dec.line;
          out.conf = dec.conf;
          out.atStart = dec.atStart;
          out.atEnd = dec.atEnd;
          out.lastLine = dec.last;
          if (this.p.lineDrift && dec.conf >= this.hmm.p.minConf && this.fixating && (dec.atStart || dec.atEnd)) {
            const L = this.hmm.lines[dec.line];
            const tx = dec.atStart ? L.x0 + 0.04 : L.x1 - 0.04;
            const ty = L.y;
            const g = this.p.driftGain * 0.08;
            // page-space error mapped back as a small viewport nudge (page ≈ inner 70% of the screen)
            this.offset.x = Math.max(-0.12, Math.min(0.12, this.offset.x + g * (tx - input.page.x) * 0.7));
            this.offset.y = Math.max(-0.12, Math.min(0.12, this.offset.y + g * (ty - input.page.y) * 0.85));
          }
        }
      }
      return out;
    }
  }

  /**
   * Per-region tracker fusion. regionErr[engine][region] = calibration error.
   * Picks the engine with the lowest error in the region of the current prediction,
   * falling back to `fallback` when a region has no score.
   */
  function pickEngine(regionErr, x, y, fallback) {
    if (!regionErr) return fallback;
    const col = Math.min(2, Math.max(0, Math.floor(x * 3)));
    const row = Math.min(2, Math.max(0, Math.floor(y * 3)));
    const region = row * 3 + col;
    let best = fallback;
    let bestE = Infinity;
    for (const eng of Object.keys(regionErr)) {
      const e = regionErr[eng] && regionErr[eng][region];
      if (Number.isFinite(e) && e < bestE) {
        bestE = e;
        best = eng;
      }
    }
    return best;
  }

  function regionIndex(x, y) {
    const col = Math.min(2, Math.max(0, Math.floor(x * 3)));
    const row = Math.min(2, Math.max(0, Math.floor(y * 3)));
    return row * 3 + col;
  }

  GT.PIPELINE_DEFAULTS = PIPELINE_DEFAULTS;
  GT.GazePipeline = GazePipeline;
  GT.pickEngine = pickEngine;
  GT.regionIndex = regionIndex;
  if (typeof module !== "undefined" && module.exports) module.exports = { GazePipeline, PIPELINE_DEFAULTS, pickEngine, regionIndex };
})(typeof window !== "undefined" ? window : globalThis);
