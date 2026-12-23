// Bakes the terrain of the FDE climb figure: node tools/figs/climb/bake.mjs OUT_DIR
// Writes height.bin (gzip, uint16 mesh heights), shade.pgm-style raw channels for encode.py,
// and route.json (the trail and its stops). Deterministic: the noise and the droplets are seeded.
import { writeFileSync, mkdirSync } from "node:fs";
import { gzipSync } from "node:zlib";

const OUT = process.argv[2];
mkdirSync(OUT, { recursive: true });
const N = 1024, MESH = 400;
let seed = 7;
const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

// gradient noise
const perm = new Uint8Array(512); { const p = [...Array(256).keys()]; for (let i = 255; i > 0; i--) { const j = (rnd() * (i + 1)) | 0; [p[i], p[j]] = [p[j], p[i]]; } for (let i = 0; i < 512; i++) perm[i] = p[i & 255]; }
const grad = (h, x, y) => { const a = (h / 256) * Math.PI * 2; return Math.cos(a) * x + Math.sin(a) * y; };
const noise = (x, y) => {
  const X = Math.floor(x), Y = Math.floor(y), fx = x - X, fy = y - Y, u = fx * fx * fx * (fx * (fx * 6 - 15) + 10), v = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  const g = (i, j) => grad(perm[perm[(X + i) & 255] + ((Y + j) & 255)], fx - i, fy - j);
  const a = g(0, 0) + (g(1, 0) - g(0, 0)) * u, b = g(0, 1) + (g(1, 1) - g(0, 1)) * u;
  return (a + (b - a) * v) * 1.5;
};
const fbm = (x, y, o) => { let s = 0, a = 0.5; for (let i = 0; i < o; i++) { s += a * noise(x, y); x = x * 2.03 + 11.3; y = y * 2.03 + 4.7; a *= 0.5; } return s; };
const ridged = (x, y, o) => { let s = 0, a = 0.5, w = 1; for (let i = 0; i < o; i++) { let n = 1 - Math.abs(noise(x, y)); n *= n * w; w = clamp(n * 1.6, 0, 1); s += n * a; x = x * 2.1 + 3.1; y = y * 2.1 + 7.9; a *= 0.5; } return s; };

// World: x to the right, z towards the reader, both -1..1. Height in the same unit.
const W = (i) => (i / (N - 1)) * 2 - 1;
const PEAKS = [[0.10, -0.22, 0.86, 0.62], [0.56, -0.34, 0.60, 0.46], [-0.42, -0.62, 0.40, 0.42], [0.92, -0.72, 0.42, 0.4], [-0.86, -0.86, 0.3, 0.4]];
const H = new Float32Array(N * N);
for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
  const x = W(i), z = W(j);
  const wx = x + 0.13 * fbm(x * 2.3 + 5, z * 2.3, 4), wz = z + 0.13 * fbm(x * 2.3, z * 2.3 + 9, 4);
  let h = 0;
  for (const [px, pz, ph, pr] of PEAKS) {
    const d = Math.hypot(wx - px, (wz - pz) * 1.02) / pr, c = Math.pow(clamp(1 - d, 0, 1), 1.35) * ph;
    h = Math.hypot(h, c) * 0.35 + Math.max(h, c) * 0.65;
  }
  const m = smooth(0.02, 0.4, h);
  h += (ridged(wx * 2.6 + 2, wz * 2.6 + 1, 6) - 0.45) * (0.05 + 0.24 * m);
  h += 0.05 * fbm(x * 1.9 + 20, z * 1.9, 3) + 0.035;
  H[j * N + i] = h;
}

// droplet erosion
const R = 3, brush = []; { let s = 0; for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) { const w = Math.max(0, R - Math.hypot(x, y)); if (w) { brush.push([y * N + x, w]); s += w; } } for (const b of brush) b[1] /= s; }
const DROPS = 900000;
for (let n = 0; n < DROPS; n++) {
  let x = R + rnd() * (N - 2 * R - 2), y = R + rnd() * (N - 2 * R - 2), dx = 0, dy = 0, v = 1, w = 1, sed = 0;
  for (let l = 0; l < 64; l++) {
    const ix = x | 0, iy = y | 0, u = x - ix, t = y - iy, k = iy * N + ix;
    const a = H[k], b = H[k + 1], c = H[k + N], d = H[k + N + 1];
    const gx = (b - a) * (1 - t) + (d - c) * t, gy = (c - a) * (1 - u) + (d - b) * u, h0 = a * (1 - u) * (1 - t) + b * u * (1 - t) + c * (1 - u) * t + d * u * t;
    dx = dx * 0.08 - gx * 0.92; dy = dy * 0.08 - gy * 0.92;
    const L = Math.hypot(dx, dy); if (L < 1e-9) break; dx /= L; dy /= L; x += dx; y += dy;
    if (x < R || y < R || x >= N - R - 1 || y >= N - R - 1) break;
    const jx = x | 0, jy = y | 0, p = x - jx, q = y - jy, m = jy * N + jx;
    const dh = H[m] * (1 - p) * (1 - q) + H[m + 1] * p * (1 - q) + H[m + N] * (1 - p) * q + H[m + N + 1] * p * q - h0;
    const cap = Math.max(-dh * 300, 0.02) * v * w * 0.012;
    if (sed > cap || dh > 0) {
      const dep = dh > 0 ? Math.min(dh, sed) : (sed - cap) * 0.3; sed -= dep;
      H[k] += dep * (1 - u) * (1 - t); H[k + 1] += dep * u * (1 - t); H[k + N] += dep * (1 - u) * t; H[k + N + 1] += dep * u * t;
    } else {
      const er = Math.min((cap - sed) * 0.3, -dh); for (const [o, bw] of brush) H[k + o] -= er * bw; sed += er;
    }
    v = Math.sqrt(Math.max(0, v * v - dh * 900 * 0.012)); w *= 0.985;
  }
}
const blur = (src, r) => { // separable box, twice
  let a = Float32Array.from(src);
  for (let pass = 0; pass < 2; pass++) { const b = new Float32Array(N * N), c = new Float32Array(N * N);
    for (let j = 0; j < N; j++) { let s = 0; for (let i = -r; i <= r; i++) s += a[j * N + clamp(i, 0, N - 1)]; for (let i = 0; i < N; i++) { b[j * N + i] = s / (2 * r + 1); s += a[j * N + Math.min(N - 1, i + r + 1)] - a[j * N + Math.max(0, i - r)]; } }
    for (let i = 0; i < N; i++) { let s = 0; for (let j = -r; j <= r; j++) s += b[clamp(j, 0, N - 1) * N + i]; for (let j = 0; j < N; j++) { c[j * N + i] = s / (2 * r + 1); s += b[Math.min(N - 1, j + r + 1) * N + i] - b[Math.max(0, j - r) * N + i]; } }
    a = c; } return a; };
{ const s = blur(H, 1); for (let k = 0; k < N * N; k++) H[k] = H[k] * 0.35 + s[k] * 0.65; }

// The trail: the cheapest walk between stops, where cost grows with slope and with being hidden from the reader.
const at = (x, z) => { const u = clamp((x + 1) / 2 * (N - 1), 0, N - 1.001), v = clamp((z + 1) / 2 * (N - 1), 0, N - 1.001), i = u | 0, j = v | 0, f = u - i, g = v - j, k = j * N + i; return (H[k] * (1 - f) + H[k + 1] * f) * (1 - g) + (H[k + N] * (1 - f) + H[k + N + 1] * f) * g; };
const EYE = [-0.15, 0.95, 2.6];
const Q = 256, idx = (i, j) => j * Q + i, qx = (i) => (i / (Q - 1)) * 2 - 1;
const hq = new Float32Array(Q * Q), hid = new Float32Array(Q * Q);
for (let j = 0; j < Q; j++) for (let i = 0; i < Q; i++) hq[idx(i, j)] = at(qx(i), qx(j));
for (let j = 0; j < Q; j++) for (let i = 0; i < Q; i++) { const x = qx(i), z = qx(j), h = hq[idx(i, j)] + 0.012; let o = 0; for (let s = 1; s < 70; s++) { const t = s / 90, px = x + (EYE[0] - x) * t, pz = z + (EYE[2] - z) * t; if (Math.abs(px) > 1 || pz > 1) break; if (at(px, pz) > h + (EYE[1] - h) * t) { o = 1; break; } } hid[idx(i, j)] = o; }
let top = 0; for (let k = 0; k < Q * Q; k++) { const x = qx(k % Q), z = qx((k / Q) | 0); if (Math.hypot(x - 0.1, z + 0.22) < 0.2 && hq[k] > hq[top]) top = k; }
let sec = -1; for (let k = 0; k < Q * Q; k++) { const x = qx(k % Q), z = qx((k / Q) | 0); if (Math.hypot(x - 0.56, z + 0.34) < 0.16 && (sec < 0 || hq[k] > hq[sec])) sec = k; }
const near = (x, z) => { let b = -1, bc = 1e9; for (let j = 0; j < Q; j++) for (let i = 0; i < Q; i++) { const d = Math.hypot(qx(i) - x, qx(j) - z); if (d > 0.09 || hid[idx(i, j)]) continue; const c = d; if (c < bc) { bc = c; b = idx(i, j); } } return b; };
const STOPS = [near(-0.52, 0.66), near(-0.02, 0.50), near(0.44, 0.22), near(0.02, 0.10), top, sec];
const walk = (s, t) => {
  const D = new Float64Array(Q * Q).fill(1e18), P = new Int32Array(Q * Q).fill(-1), heap = [[0, s]]; D[s] = 0;
  const push = (e) => { heap.push(e); let i = heap.length - 1; while (i) { const p = (i - 1) >> 1; if (heap[p][0] <= heap[i][0]) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; } };
  const pop = () => { const r = heap[0], l = heap.pop(); if (heap.length) { heap[0] = l; let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++; if (heap[i][0] <= heap[c][0]) break; [heap[c], heap[i]] = [heap[i], heap[c]]; i = c; } } return r; };
  while (heap.length) { const [d, k] = pop(); if (k === t) break; if (d > D[k]) continue; const i = k % Q, j = (k / Q) | 0;
    for (let b = -2; b <= 2; b++) for (let a = -2; a <= 2; a++) { if (!a && !b) continue; const x = i + a, y = j + b; if (x < 1 || y < 1 || x > Q - 2 || y > Q - 2) continue; const m = idx(x, y), run = Math.hypot(a, b) * 2 / (Q - 1), g = Math.abs(hq[m] - hq[k]) / run; const c = run * (1 + 7 * g * g + 3 * hid[m]); if (d + c < D[m]) { D[m] = d + c; P[m] = k; push([D[m], m]); } } }
  const out = []; for (let k = t; k >= 0; k = P[k]) out.push([qx(k % Q), qx((k / Q) | 0)]); return out.reverse();
};
let pts = [], marks = [0];
for (let s = 0; s + 1 < STOPS.length; s++) { let seg = walk(STOPS[s], STOPS[s + 1]); for (let r = 0; r < 10; r++) seg = seg.map((p, i) => (i && i < seg.length - 1) ? [(seg[i - 1][0] + 2 * p[0] + seg[i + 1][0]) / 4, (seg[i - 1][1] + 2 * p[1] + seg[i + 1][1]) / 4] : p); pts = pts.concat(s ? seg.slice(1) : seg); marks.push(pts.length - 1); }
const cum = [0]; for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
const total = cum.at(-1), M = 420, trail = []; for (let n = 0, i = 0; n < M; n++) { const d = (n / (M - 1)) * total; while (i < pts.length - 2 && cum[i + 1] < d) i++; const f = clamp((d - cum[i]) / (cum[i + 1] - cum[i] || 1), 0, 1); trail.push([pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f]); }
for (let r = 0; r < 6; r++) for (let i = 1; i < M - 1; i++) for (let a = 0; a < 2; a++) trail[i][a] = (trail[i - 1][a] + 2 * trail[i][a] + trail[i + 1][a]) / 4;

// light: sun from the upper left, soft shadow, sky occlusion
const cell = 2 / (N - 1), sun = (() => { const v = [-0.78, 0.62, 0.30], l = Math.hypot(...v); return v.map((c) => c / l); })();
const soft = blur(H, 2), lam = new Float32Array(N * N), sha = new Float32Array(N * N), occ = new Float32Array(N * N);
for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
  const k = j * N + i, i0 = Math.max(0, i - 1), i1 = Math.min(N - 1, i + 1), j0 = Math.max(0, j - 1), j1 = Math.min(N - 1, j + 1);
  const gx = (H[j * N + i1] - H[j * N + i0]) / ((i1 - i0) * cell), gz = (H[j1 * N + i] - H[j0 * N + i]) / ((j1 - j0) * cell), l = Math.hypot(gx, 1, gz);
  lam[k] = clamp((-gx * sun[0] + sun[1] - gz * sun[2]) / l, 0, 1);
  let s = 1; const h = H[k]; for (let q = 3; q < 260; q += 1 + q * 0.06) { const x = i + sun[0] * q / 0.84, y = j + sun[2] * q / 0.84; if (x < 0 || y < 0 || x > N - 1 || y > N - 1) break; const e = soft[(y | 0) * N + (x | 0)] - (h + sun[1] * q * cell / 0.84); if (e > 0) { s = 0; break; } s = Math.min(s, clamp(1 + 14 * e / (q * cell) , 0, 1)); } sha[k] = s;
  let o = 0; for (let d = 0; d < 12; d++) { const a = d / 12 * Math.PI * 2, c = Math.cos(a), n = Math.sin(a); let m = 0; for (let q = 2; q < 90; q *= 1.6) { const x = clamp(i + c * q, 0, N - 1) | 0, y = clamp(j + n * q, 0, N - 1) | 0; m = Math.max(m, (H[y * N + x] - h) / (q * cell)); } o += m / Math.hypot(m, 1); } occ[k] = 1 - o / 12;
}
const out = Buffer.alloc(N * N * 3); for (let k = 0; k < N * N; k++) { out[k * 3] = 255 * lam[k]; out[k * 3 + 1] = 255 * sha[k]; out[k * 3 + 2] = 255 * clamp((occ[k] - 0.3) / 0.7, 0, 1); }
writeFileSync(`${OUT}/shade.ppm`, Buffer.concat([Buffer.from(`P6 ${N} ${N} 255\n`), out]));

// mesh heights, delta coded along the row so gzip works
let lo = 1e9, hi = -1e9; for (const h of H) { lo = Math.min(lo, h); hi = Math.max(hi, h); }
const mh = new Uint16Array(MESH * MESH); for (let j = 0; j < MESH; j++) for (let i = 0; i < MESH; i++) mh[j * MESH + i] = Math.round((at((i / (MESH - 1)) * 2 - 1, (j / (MESH - 1)) * 2 - 1) - lo) / (hi - lo) * 16383);
const hb = Buffer.alloc(MESH * MESH * 2); for (let j = 0; j < MESH; j++) for (let i = 0; i < MESH; i++) { const k = j * MESH + i, p = i ? mh[k - 1] : j ? mh[k - MESH] : 0, d = mh[k] - p, z = d >= 0 ? d * 2 : -d * 2 - 1; hb[k] = z & 255; hb[MESH * MESH + k] = z >> 8; }
writeFileSync(`${OUT}/height.bin`, gzipSync(hb, { level: 9 }));
const frac = marks.map((m) => +(cum[m] / total).toFixed(4));
writeFileSync(`${OUT}/route.json`, JSON.stringify({ mesh: MESH, lo: +lo.toFixed(5), hi: +hi.toFixed(5), stops: frac, trail: trail.flat().map((v) => +v.toFixed(4)) }));
console.log({ lo, hi, frac, stops: STOPS.map((k) => [qx(k % Q).toFixed(2), qx((k / Q) | 0).toFixed(2), hq[k].toFixed(2)]) });
