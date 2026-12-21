/* Shipped tracker and detector defaults. The optimizer writes the winning numbers here
   after a simulation search. Real-eye recordings have not been measured yet. */
(function (root) {
  "use strict";
  const GT = (root.GT = root.GT || {});

  GT.SHIPPED = {
    version: 4,
    method: "hybrid",
    filter: { minCutoff: 0.76, beta: 3.61, dCutoff: 1.0 },
    pipeline: {
      adaptiveSmooth: true,
      outlierReject: true,
      offscreenRobust: true,
      // Ablation on 800 simulated sessions: HMM decode and line-drift correction
      // lowered turns caught, so they stay in the code behind a setting and ship off.
      hmmDecode: false,
      lineDrift: false,
      fusionPerRegion: true,
      offRange: 0.5,
      offMargin: 0.08,
      driftGain: 0.27,
      saccadeSpeed: 1.8,
      fixCutoff: 0.5,
      sacCutoff: 3.25,
      fixBeta: 1.2,
      sacBeta: 4.0,
    },
    detector: {
      returnAmp: 0.3,
      returnWindow: 0.45,
      returnRefractory: 0.6,
      returnMaxUp: 0.2,
      returnFromMin: 0.3,
      returnToMax: 0.7,
      upAmp: 0.45,
      settleTime: 0.65,
      landLeftMax: 0.6,
      nearEndFrac: 0.95,
      yLowMin: 0.5,
      minLines: 3,
      minPageTime: 4.6,
      cooldown: 1.4,
      useLayout: true,
    },
    endzone: {
      endDwell: 1.05,
      approachWindow: 3,
      approachMin: 0.22,
      stillWindow: 0.45,
      stillMax: 0.1,
      lineGate: true,
      zoneScale: 0.7,
    },
    hmm: { sigmaY: 0.07, minConf: 0.45 },
    ridge: { stretch: 0.5 },
    driftGain: 0.45,
    dwellTime: 0.9,
    gestureHold: 0.3,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = GT.SHIPPED;
})(typeof window !== "undefined" ? window : globalThis);
