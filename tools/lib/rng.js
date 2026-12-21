"use strict";

function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function gauss(r) {
  let u = 0;
  while (!u) u = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

function pick(r, a, b) {
  return a + (b - a) * r();
}

function pickInt(r, a, b) {
  return a + Math.floor(r() * (b - a + 1));
}

module.exports = { rng, gauss, pick, pickInt };
