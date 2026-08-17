// Morph3d: sphere → cube → cone → sphere — the "shaping3d" state.
// The sphere keeps the lat/long lattice of the other 3D modes. Cube and
// cone get their own even surface samples (a grid per cube face; slant-
// spaced rings on the cone + its base) so holds don't inherit the sphere's
// rings. Correspondence for the morph is by direction from the origin.
// Depth shading and the shared projector match the other 3D lattice modes.

import type { Dot, ModeFrame } from './types';
import { finalizeFrame, makeProj, radiusScale } from './core';

type Pt = [number, number, number];

function smoothE(x: number): number {
  return x * x * (3 - 2 * x);
}

const CUBE_HALF = 0.78;
const CONE_AY = 1.0;
const CONE_BY = -0.78;
const CONE_BR = 0.9;

const HOLD = 1.4;
const MORPH = 0.9;
const SEG = HOLD + MORPH;

function makeSphere(latRings: number, lonDensity: number): Pt[] {
  const pts: Pt[] = [];
  for (let li = 0; li <= latRings; li++) {
    const lat = -Math.PI / 2 + (li / latRings) * Math.PI;
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);
    const lonCount = Math.max(1, Math.round(Math.abs(cosLat) * lonDensity));
    for (let lj = 0; lj < lonCount; lj++) {
      const lon = (lj / lonCount) * 2 * Math.PI;
      pts.push([cosLat * Math.cos(lon), sinLat, cosLat * Math.sin(lon)]);
    }
  }
  return pts;
}

function gridUV(n: number): Array<[number, number]> {
  if (n <= 0) return [];
  if (n === 1) return [[0.5, 0.5]];
  // Inclusive 0..1: same count as an inset grid, stretched to the vertices.
  const cols = Math.max(2, Math.round(Math.sqrt(n)));
  const rows = Math.max(2, Math.ceil(n / cols));
  const out: Array<[number, number]> = [];
  let k = 0;
  for (let r = 0; r < rows; r++) {
    const nc = r === rows - 1 ? n - k : cols;
    for (let c = 0; c < nc; c++, k++) {
      const u = nc <= 1 ? 0.5 : c / (nc - 1);
      const v = r / (rows - 1);
      out.push([u, v]);
    }
  }
  return out;
}

function makeCube(n: number): Pt[] {
  const S = CUBE_HALF;
  const base = Math.floor(n / 6);
  const extra = n % 6;
  // center, u-axis, v-axis — u/v run across the face in [-S, S]
  const faces: Array<[Pt, Pt, Pt]> = [
    [[S, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[-S, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, S, 0], [1, 0, 0], [0, 0, 1]],
    [[0, -S, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, S], [1, 0, 0], [0, 1, 0]],
    [[0, 0, -S], [1, 0, 0], [0, 1, 0]]
  ];
  const pts: Pt[] = [];
  for (let f = 0; f < 6; f++) {
    const [c, au, av] = faces[f];
    for (const [u, v] of gridUV(base + (f < extra ? 1 : 0))) {
      const su = S * (2 * u - 1);
      const sv = S * (2 * v - 1);
      pts.push([
        c[0] + au[0] * su + av[0] * sv,
        c[1] + au[1] * su + av[1] * sv,
        c[2] + au[2] * su + av[2] * sv
      ]);
    }
  }
  return pts;
}

function weightedCounts(weights: number[], total: number): number[] {
  const sum = weights.reduce((a, b) => a + b, 0) || 1;
  const exact = weights.map((w) => (total * w) / sum);
  const counts = exact.map((x) => Math.floor(x));
  let left = total - counts.reduce((a, b) => a + b, 0);
  const order = exact.map((x, i) => [x - counts[i], i] as [number, number]);
  order.sort((a, b) => b[0] - a[0]);
  for (let i = 0; i < left; i++) counts[order[i][1]]++;
  return counts;
}

// Even rings: equally spaced in the radial parameter, count ∝ circumference.
function polarRings(n: number): Array<[number, number]> {
  if (n <= 0) return [];
  if (n === 1) return [[0, 0]];
  const nRings = Math.max(1, Math.round(Math.sqrt(n)));
  const rhos: number[] = [];
  const w: number[] = [];
  for (let k = 0; k < nRings; k++) {
    const rho = (k + 0.5) / nRings;
    rhos.push(rho);
    w.push(rho);
  }
  const counts = weightedCounts(w, n);
  const out: Array<[number, number]> = [];
  for (let k = 0; k < nRings; k++) {
    const c = counts[k];
    for (let j = 0; j < c; j++) out.push([rhos[k], ((j + 0.5) / c) * Math.PI * 2]);
  }
  return out;
}

function makeCone(n: number): Pt[] {
  const h = CONE_AY - CONE_BY;
  const aLat = Math.PI * CONE_BR * Math.hypot(CONE_BR, h);
  const aBase = Math.PI * CONE_BR * CONE_BR;
  const nLat = Math.max(0, Math.min(n, Math.round((n * aLat) / (aLat + aBase))));
  const pts: Pt[] = [];
  for (const [s, th] of polarRings(nLat)) {
    const r = s * CONE_BR;
    pts.push([r * Math.cos(th), CONE_AY - s * h, r * Math.sin(th)]);
  }
  for (const [s, th] of polarRings(n - nLat)) {
    const r = s * CONE_BR;
    pts.push([r * Math.cos(th), CONE_BY, r * Math.sin(th)]);
  }
  return pts;
}

// Reorder `dst` so dst[i] is the sample whose direction best matches src[i].
function align(src: Pt[], dst: Pt[]): Pt[] {
  const n = src.length;
  const dir: Pt[] = dst.map((p) => {
    const l = Math.hypot(p[0], p[1], p[2]) || 1;
    return [p[0] / l, p[1] / l, p[2] / l];
  });
  const used = new Uint8Array(n);
  const out: Pt[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const s = src[i];
    let best = 0;
    let bestDot = -2;
    for (let j = 0; j < n; j++) {
      if (used[j]) continue;
      const d = s[0] * dir[j][0] + s[1] * dir[j][1] + s[2] * dir[j][2];
      if (d > bestDot) {
        bestDot = d;
        best = j;
      }
    }
    used[best] = 1;
    out[i] = dst[best];
  }
  return out;
}

export const frameMorph3d: ModeFrame = (size, t, o) => {
  const tc = t % (SEG * 3);
  const k = Math.floor(tc / SEG);
  const local = tc - k * SEG;
  const m = local > HOLD ? smoothE((local - HOLD) / MORPH) : 0;

  const sph = makeSphere(o.latRings ?? 17, o.lonDensity ?? 44);
  const n = sph.length;
  const cycle = [sph, align(sph, makeCube(n)), align(sph, makeCone(n))];
  const a = cycle[k];
  const b = cycle[(k + 1) % 3];

  const cx = size / 2;
  const cy = size / 2;
  const scale = (size / 2) * 0.82;
  const tilt = 0.4 + 0.06 * Math.sin(t * 0.35);
  const proj = makeProj(t * 0.4, tilt, cx, cy, scale);
  const rs = radiusScale(size, o.rsPow ?? 0.6);
  const pulse = 1 + 0.02 * Math.sin(local * 3.1);

  const dots: Dot[] = [];
  for (let i = 0; i < n; i++) {
    const pa = a[i];
    const pb = b[i];
    const x = (pa[0] + (pb[0] - pa[0]) * m) * pulse;
    const y = (pa[1] + (pb[1] - pa[1]) * m) * pulse;
    const z0 = (pa[2] + (pb[2] - pa[2]) * m) * pulse;
    const [px, py, z] = proj(x, y, z0);
    const depth = (z + 1) / 2;
    dots.push({
      x: px,
      y: py,
      z,
      r: ((o.rBase ?? 0.6) + (o.rDepth ?? 1.7) * depth) * rs,
      white: (o.inkFar ?? 0.62) - (o.inkSpan ?? 0.54) * depth
    });
  }
  return finalizeFrame(dots, [], o.rMin);
};
