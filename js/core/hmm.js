/* Reading-aware line decoder.
   Webcam gaze is too noisy to name the line from y alone, but reading has a shape:
   the eyes stay on a line, then jump back left onto the next one. A hidden Markov
   model over lines uses that shape. Line starts and ends are known targets, so a
   confident decode also gives free drift correction while the person reads. */
(function (root) {
  "use strict";
  const GT = (root.GT = root.GT || {});

  const HMM_DEFAULTS = {
    stay: 0.92,
    next: 0.06,
    prev: 0.015,
    skip: 0.005,
    sigmaY: 0.045, // page units; about one line of webcam vertical noise
    startBoost: 0.35, // extra probability of advancing when x jumps left
    endX: 0.72,
    startX: 0.28,
    minConf: 0.45,
  };

  function gauss(x, mu, s) {
    const z = (x - mu) / s;
    return Math.exp(-0.5 * z * z);
  }

  class LineHMM {
    constructor(opts = {}) {
      this.p = Object.assign({}, HMM_DEFAULTS, opts);
      this.reset([]);
    }

    setParams(opts) {
      Object.assign(this.p, opts || {});
    }

    /** lines: [{y, x0, x1}] in page coordinates, y = line centre 0–1. */
    reset(lines) {
      this.lines = lines || [];
      this.n = this.lines.length;
      this.alpha = this.n ? new Array(this.n).fill(1 / this.n) : [];
      this.line = 0;
      this.conf = 0;
      this.prevX = null;
      this.prevY = null;
    }

    /**
     * s = {x, y, valid}. Returns {line, conf, y, atStart, atEnd} or null.
     * line is 0-based. y is the decoded line centre.
     */
    update(s) {
      if (!this.n || !s || !s.valid || !Number.isFinite(s.x) || !Number.isFinite(s.y)) {
        return this.n ? { line: this.line, conf: this.conf, y: this.lines[this.line].y, atStart: false, atEnd: false } : null;
      }
      const p = this.p;
      const jumpedLeft = this.prevX != null && this.prevX - s.x >= 0.22 && s.x <= p.startX + 0.15;
      const transNext = jumpedLeft ? Math.min(0.55, p.next + p.startBoost) : p.next;
      const prior = new Array(this.n);
      for (let j = 0; j < this.n; j++) {
        let v = this.alpha[j] * p.stay;
        if (j > 0) v += this.alpha[j - 1] * transNext;
        if (j + 1 < this.n) v += this.alpha[j + 1] * p.prev;
        if (j > 1) v += this.alpha[j - 2] * p.skip;
        prior[j] = v;
      }
      let Z = 0;
      for (let j = 0; j < this.n; j++) {
        const em = gauss(s.y, this.lines[j].y, p.sigmaY);
        // Prefer the line whose x-range contains the gaze, weakly.
        const L = this.lines[j];
        const xFit = s.x >= L.x0 - 0.08 && s.x <= L.x1 + 0.08 ? 1 : 0.7;
        prior[j] *= em * xFit;
        Z += prior[j];
      }
      if (!(Z > 0)) {
        this.alpha = new Array(this.n).fill(1 / this.n);
      } else {
        for (let j = 0; j < this.n; j++) this.alpha[j] = prior[j] / Z;
      }
      let best = 0;
      for (let j = 1; j < this.n; j++) if (this.alpha[j] > this.alpha[best]) best = j;
      this.line = best;
      this.conf = this.alpha[best];
      this.prevX = s.x;
      this.prevY = s.y;
      const L = this.lines[best];
      return {
        line: best,
        conf: this.conf,
        y: L.y,
        atStart: s.x <= Math.max(p.startX, L.x0 + 0.12),
        atEnd: s.x >= Math.min(p.endX, L.x1 - 0.08),
        last: best === this.n - 1,
      };
    }
  }

  /** Build HMM lines from the reader's measured line boxes (page pixels). */
  function linesFromBoxes(boxes, pw, ph) {
    return (boxes || []).map((b) => ({
      y: ((b.top + b.bottom) / 2) / ph,
      x0: b.left / pw,
      x1: b.right / pw,
    }));
  }

  GT.HMM_DEFAULTS = HMM_DEFAULTS;
  GT.LineHMM = LineHMM;
  GT.linesFromBoxes = linesFromBoxes;
  if (typeof module !== "undefined" && module.exports) module.exports = { LineHMM, HMM_DEFAULTS, linesFromBoxes };
})(typeof window !== "undefined" ? window : globalThis);
