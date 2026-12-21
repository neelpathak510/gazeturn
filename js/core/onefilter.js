/* One Euro filter (Casiez, Roussel & Vogel, CHI 2012).
   Smooths jitter heavily while the gaze is still, and follows quickly when it moves fast,
   so fixations look steady but jumps between lines are not blurred away. */
(function (root) {
  "use strict";
  const GT = (root.GT = root.GT || {});

  function smoothingFactor(dt, cutoffHz) {
    const r = 2 * Math.PI * cutoffHz * dt;
    return r / (r + 1);
  }

  class OneEuroFilter {
    constructor(opts = {}) {
      this.minCutoff = opts.minCutoff ?? 1.0; // Hz: lower = smoother when still
      this.beta = opts.beta ?? 2.5; // how fast the cutoff rises with speed
      this.dCutoff = opts.dCutoff ?? 1.0; // Hz: smoothing of the speed estimate
      this.reset();
    }

    reset() {
      this.tPrev = null;
      this.xPrev = 0;
      this.dxPrev = 0;
    }

    filter(x, t) {
      if (this.tPrev === null) {
        this.tPrev = t;
        this.xPrev = x;
        this.dxPrev = 0;
        return x;
      }
      let dt = t - this.tPrev;
      if (!(dt > 0)) dt = 1 / 60;
      if (dt > 0.5) {
        // Long gap (face lost, blink run): start fresh instead of dragging the old value along.
        this.tPrev = t;
        this.xPrev = x;
        this.dxPrev = 0;
        return x;
      }
      const dx = (x - this.xPrev) / dt;
      const aD = smoothingFactor(dt, this.dCutoff);
      const dxHat = aD * dx + (1 - aD) * this.dxPrev;
      const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
      const a = smoothingFactor(dt, cutoff);
      const xHat = a * x + (1 - a) * this.xPrev;
      this.tPrev = t;
      this.xPrev = xHat;
      this.dxPrev = dxHat;
      return xHat;
    }
  }

  /**
   * Two-speed One Euro: heavy smoothing while the eyes are still (a fixation),
   * light smoothing when they jump (a saccade). Speed is estimated from the raw signal.
   */
  class AdaptiveOneEuro {
    constructor(opts = {}) {
      this.fixCutoff = opts.fixCutoff ?? 0.7;
      this.sacCutoff = opts.sacCutoff ?? 2.4;
      this.fixBeta = opts.fixBeta ?? 1.2;
      this.sacBeta = opts.sacBeta ?? 4.0;
      this.saccadeSpeed = opts.saccadeSpeed ?? 1.8;
      this.inner = new OneEuroFilter({ minCutoff: this.fixCutoff, beta: this.fixBeta, dCutoff: opts.dCutoff ?? 1 });
      this.reset();
    }
    reset() {
      this.inner.reset();
      this.xPrev = null;
      this.tPrev = null;
      this.fixating = true;
    }
    filter(x, t) {
      if (this.xPrev != null && this.tPrev != null) {
        const dt = Math.max(1 / 120, t - this.tPrev);
        const speed = Math.abs(x - this.xPrev) / dt;
        this.fixating = speed < this.saccadeSpeed;
        this.inner.minCutoff = this.fixating ? this.fixCutoff : this.sacCutoff;
        this.inner.beta = this.fixating ? this.fixBeta : this.sacBeta;
      }
      this.xPrev = x;
      this.tPrev = t;
      return this.inner.filter(x, t);
    }
  }

  GT.OneEuroFilter = OneEuroFilter;
  GT.AdaptiveOneEuro = AdaptiveOneEuro;
  if (typeof module !== "undefined" && module.exports) module.exports = { OneEuroFilter, AdaptiveOneEuro };
})(typeof window !== "undefined" ? window : globalThis);
