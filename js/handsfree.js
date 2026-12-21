/* Hands-free controls: gaze dwell on [data-dwell] targets, plus face gestures.
   Before calibration there is no screen gaze, so gestures alone advance the flow.
   Developer tools (cursor test, recording) may still use a mouse. */
(function (root) {
  "use strict";
  const GT = (root.GT = root.GT || {});

  function visibleTargets() {
    return Array.from(document.querySelectorAll("[data-dwell]")).filter((n) => {
      if (n.disabled || n.hidden) return false;
      const r = n.getBoundingClientRect();
      if (r.width < 8 || r.height < 8) return false;
      const st = getComputedStyle(n);
      if (st.display === "none" || st.visibility === "hidden" || Number(st.opacity) === 0) return false;
      if (n.closest("[hidden]")) return false;
      return true;
    });
  }

  function zonesFromDom() {
    return visibleTargets().map((n) => {
      const r = n.getBoundingClientRect();
      const pad = 10;
      return {
        id: n.dataset.dwell,
        node: n,
        x0: (r.left - pad) / innerWidth,
        x1: (r.right + pad) / innerWidth,
        y0: (r.top - pad) / innerHeight,
        y1: (r.bottom + pad) / innerHeight,
      };
    });
  }

  class HandsFree {
    constructor(opts = {}) {
      this.dwellTime = opts.dwellTime ?? 0.9;
      this.detector = new GT.DwellDetector(this.dwellTime);
      this.gestures = {
        brow: new GT.HoldGesture(opts.brow ?? 0.45, opts.hold ?? 0.3),
        jaw: new GT.HoldGesture(opts.jaw ?? 0.35, opts.hold ?? 0.3),
        blink: new GT.HoldGesture(opts.blink ?? 0.6, 0.6),
      };
      this.onAction = opts.onAction || function () {};
      this.ring = null;
      this.lastKey = "";
    }

    setThresholds(s) {
      this.dwellTime = s.dwellTime;
      this.detector.dwellTime = s.dwellTime;
      this.gestures.brow.threshold = s.thresholds.brow;
      this.gestures.jaw.threshold = s.thresholds.jaw;
      this.gestures.blink.threshold = s.thresholds.blink;
      this.gestures.brow.hold = s.gestureHold;
      this.gestures.jaw.hold = s.gestureHold;
    }

    refresh() {
      const zones = zonesFromDom();
      const key = zones.map((z) => z.id + z.x0.toFixed(3) + z.y0.toFixed(3)).join("|");
      if (key !== this.lastKey) {
        this.detector.setZones(zones);
        this.lastKey = key;
      }
      this.zones = zones;
    }

    paint(progress, gaze) {
      const ring = this.ring || (this.ring = document.getElementById("dwell-ring"));
      if (!ring) return;
      let best = null;
      let p = 0;
      for (const z of this.zones || []) {
        const v = progress[z.id] || 0;
        if (v > p) {
          p = v;
          best = z;
        }
      }
      if (!best || p <= 0.02 || !gaze || !gaze.valid) {
        ring.hidden = true;
        return;
      }
      ring.hidden = false;
      ring.style.setProperty("--p", p.toFixed(3));
      ring.style.left = gaze.x * innerWidth + "px";
      ring.style.top = gaze.y * innerHeight + "px";
    }

    /** Call every camera frame. gaze is viewport 0–1; scores from GT.gestureScores. */
    update(t, gaze, scores, calibrated) {
      this.refresh();
      if (calibrated && gaze && Number.isFinite(gaze.x)) {
        const res = this.detector.update(t, gaze.x, gaze.y, !!gaze.valid);
        this.paint(res.progress, gaze);
        if (res.fired) this.onAction(res.fired, "dwell");
      } else {
        this.paint({}, gaze);
      }
      if (!scores) return;
      if (this.gestures.brow.update(t, scores.brow)) this.onAction("gesture-brow", "gesture");
      if (this.gestures.jaw.update(t, scores.jaw)) this.onAction("gesture-jaw", "gesture");
      if (this.gestures.blink.update(t, scores.blink)) this.onAction("gesture-blink", "gesture");
    }
  }

  GT.HandsFree = HandsFree;
  GT.handsFreeZones = zonesFromDom;
})(typeof window !== "undefined" ? window : globalThis);
