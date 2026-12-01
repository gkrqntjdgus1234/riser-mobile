// Riser AI v3 (자바스크립트판) — riser_ai/pipeline/v3 의 cnnx.py · lines3.py · exp_det.py · riser_v3.py 를 그대로 옮김 (2026-12-01)
// 바꾼 것 없음. 파이썬의 round(반올림 짝수), statistics.median, PIL LANCZOS 축소까지 같은 계산으로 맞춤.
// 브라우저(웹 워커)와 node 에서 같이 씀: RiserV3.detect(rgb, W, H, run512, sizes, onTile) → dets, RiserV3.run(dets, W, H) → 판정
(function (G) {
'use strict';
const SIZES = [960, 1088, 1216], LIM = 0.09, MIN_R = 0.03, POS = [['L', .15], ['C', .5], ['R', .85]], STD_RISER_MM = 160;
const EXTRA_K = 0.5, RES_K = 0.0;

// ── 공통 ─────────────────────────────────────────────
const median = a => { const s = Array.from(a).sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
const pyRound = x => { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };   // 파이썬 round (짝수 쪽)
const sum = a => { let s = 0; for (const v of a) s += v; return s; };

// ── PIL Image.resize(LANCZOS) 와 같은 계산 (8비트 고정소수점, 가로 먼저 → 세로) ──
const PREC = 22;
function lanczos(x) { if (-3 <= x && x < 3) { const s = v => v === 0 ? 1 : Math.sin(Math.PI * v) / (Math.PI * v); return s(x) * s(x / 3); } return 0; }
function coeffs(inSize, outSize) {
  const scale = inSize / outSize, fs = Math.max(1, scale), support = 3 * fs, ss = 1 / fs, list = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize; xmax -= xmin;
    const k = new Float64Array(xmax); let ww = 0;
    for (let x = 0; x < xmax; x++) { const w = lanczos((x + xmin - center + 0.5) * ss); k[x] = w; ww += w; }
    const ki = new Int32Array(xmax);
    for (let x = 0; x < xmax; x++) { const v = ww !== 0 ? k[x] / ww : k[x]; ki[x] = v < 0 ? Math.trunc(-0.5 + v * (1 << PREC)) : Math.trunc(0.5 + v * (1 << PREC)); }
    list.push([xmin, ki]);
  }
  return list;
}
const clip8 = v => v >= (1 << PREC) * 256 ? 255 : v <= 0 ? 0 : Math.floor(v / (1 << PREC));
// src: RGBA(4) 또는 RGB(3) 바이트, 결과: RGB 바이트
function resizeLanczos(src, W, H, ch, w, h) {
  const half = 1 << (PREC - 1);
  let tmp, tw = W;
  if (w !== W) {
    const cx = coeffs(W, w); tmp = new Uint8Array(w * H * 3); tw = w;
    for (let y = 0; y < H; y++) { const ro = y * W * ch, wo = y * w * 3;
      for (let x = 0; x < w; x++) { const [xmin, k] = cx[x]; let r = half, g = half, b = half;
        for (let i = 0, p = ro + xmin * ch; i < k.length; i++, p += ch) { const c = k[i]; r += src[p] * c; g += src[p + 1] * c; b += src[p + 2] * c; }
        tmp[wo + x * 3] = clip8(r); tmp[wo + x * 3 + 1] = clip8(g); tmp[wo + x * 3 + 2] = clip8(b); } }
  } else { tmp = new Uint8Array(W * H * 3); for (let i = 0, j = 0; i < W * H; i++, j += ch) { tmp[i * 3] = src[j]; tmp[i * 3 + 1] = src[j + 1]; tmp[i * 3 + 2] = src[j + 2]; } }
  if (h === H) return tmp;
  const cy = coeffs(H, h), out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) { const [ymin, k] = cy[y];
    for (let x = 0; x < w; x++) { let r = half, g = half, b = half;
      for (let i = 0; i < k.length; i++) { const p = ((ymin + i) * tw + x) * 3, c = k[i]; r += tmp[p] * c; g += tmp[p + 1] * c; b += tmp[p + 2] * c; }
      const o = (y * w + x) * 3; out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b); } }
  return out;
}

// ── cnnx.tiled: 긴 변 T 로 줄여 512 조각(겹침 128) 추론, 겹친 곳 가중 평균 ──
// run512(Float32Array 3·512·512) → Float32Array 2·512·512 (logit)
async function tiled(rgb, W, H, ch, T, run512, onTile, ov = 128) {
  const k = T / Math.max(W, H), w = pyRound(W * k), h = pyRound(H * k), S = 512;
  const im = resizeLanczos(rgb, W, H, ch, w, h);
  const acc = new Float32Array(2 * h * w), wt = new Float32Array(h * w);
  const starts = n => { if (n <= S) return [0]; const st = []; for (let v = 0; v < n - S; v += S - ov) st.push(v); st.push(n - S); return [...new Set(st)].sort((a, b) => a - b); };
  const ramp = new Float32Array(S); for (let i = 0; i < S; i++) ramp[i] = Math.min(Math.min(i + 1, S - i), ov) / ov;
  const ys = starts(h), xs = starts(w), x = new Float32Array(3 * S * S); let done = 0;
  for (const y0 of ys) for (const x0 of xs) {
    const hh = Math.min(S, h - y0), ww = Math.min(S, w - x0);
    x.fill(-0.5);
    for (let yy = 0; yy < hh; yy++) for (let xx = 0; xx < ww; xx++) { const p = ((y0 + yy) * w + x0 + xx) * 3, q = yy * S + xx;
      x[q] = im[p] / 255 - 0.5; x[S * S + q] = im[p + 1] / 255 - 0.5; x[2 * S * S + q] = im[p + 2] / 255 - 0.5; }
    const lg = await run512(x);
    for (let c = 0; c < 2; c++) for (let yy = 0; yy < hh; yy++) for (let xx = 0; xx < ww; xx++) {
      const pv = 1 / (1 + Math.exp(-lg[c * S * S + yy * S + xx])), wv = ramp[yy] * ramp[xx], o = (y0 + yy) * w + x0 + xx;
      acc[c * h * w + o] += pv * wv; if (c === 0) wt[o] += wv; }
    done++; if (onTile) onTile(done, ys.length * xs.length);
  }
  for (let c = 0; c < 2; c++) for (let i = 0; i < h * w; i++) acc[c * h * w + i] /= Math.max(wt[i], 1e-6);
  return { p: acc, w, h };
}
function tileCount(W, H, T, ov = 128) {
  const k = T / Math.max(W, H), w = pyRound(W * k), h = pyRound(H * k), S = 512;
  const n = v => v <= S ? 1 : new Set([...Array(Math.ceil((v - S) / (S - ov))).keys()].map(i => i * (S - ov)).concat([v - S])).size;
  return n(w) * n(h);
}

// ── lines3 ─────────────────────────────────────────
function ridgePoints(P, off, h, w, thr = 0.25, step = 2) {
  const pts = [];
  for (let x = 0; x < w; x += step) for (let y = 1; y < h - 1; y++) {
    const b = P[off + y * w + x], a = P[off + (y - 1) * w + x], c = P[off + (y + 1) * w + x];
    if (b >= a && b > c && b > thr) { const d = a - 2 * b + c; pts.push([x, y + (d !== 0 ? 0.5 * (a - c) / d : 0), b]); }
  }
  return pts;
}
function track(pts, w, tol = 2.5, gap = null) {
  gap = gap || Math.max(12, Math.trunc(0.06 * w));
  const by = new Map(); for (const [x, y, s] of pts) { if (!by.has(x)) by.set(x, []); by.get(x).push([y, s]); }
  let act = []; const done = [];
  for (const x of [...by.keys()].sort((a, b) => a - b)) {
    const keep = []; for (const t of act) { if (x - t.x[t.x.length - 1] > gap) done.push(t); else keep.push(t); }
    act = keep; const used = new Set();
    const cands = by.get(x).slice().sort((p, q) => q[1] - p[1]);
    for (const [y, s] of cands) {
      let best = null;
      for (let i = 0; i < act.length; i++) {
        if (used.has(i)) continue;
        const t = act[i], n = t.x.length, sl = n >= 6 ? (t.y[n - 1] - t.y[n - 6]) / (t.x[n - 1] - t.x[n - 6]) : 0;
        const pred = t.y[n - 1] + sl * (x - t.x[n - 1]), d = Math.abs(y - pred);
        if (d <= tol + 0.02 * (x - t.x[n - 1]) && (best === null || d < best[0])) best = [d, i];
      }
      if (best) { const t = act[best[1]]; used.add(best[1]); t.x.push(x); t.y.push(y); t.s.push(s); }
      else { act.push({ x: [x], y: [y], s: [s] }); used.add(act.length - 1); }
    }
  }
  return done.concat(act);
}
function fitLine(xs, ys, ws0) {
  const n = xs.length, ws = ws0 ? Float64Array.from(ws0) : new Float64Array(n).fill(1);
  let sw = 0, sx = 0; for (let i = 0; i < n; i++) { sw += ws[i]; sx += ws[i] * xs[i]; } const xm = sx / sw;
  let a = 0, b = 0; const r = new Float64Array(n);
  for (let it = 0; it < 2; it++) {
    let S0 = 0, S1 = 0, S2 = 0, T0 = 0, T1 = 0;
    for (let i = 0; i < n; i++) { const q = ws[i] * ws[i], dx = xs[i] - xm; S0 += q; S1 += q * dx; S2 += q * dx * dx; T0 += q * ys[i]; T1 += q * dx * ys[i]; }
    const det = S0 * S2 - S1 * S1;
    if (Math.abs(det) > 1e-12 * Math.max(1, S0 * S2)) { a = (T0 * S2 - S1 * T1) / det; b = (S0 * T1 - S1 * T0) / det; } else if (S0 > 0) { a = T0 / S0; b = 0; }
    for (let i = 0; i < n; i++) r[i] = ys[i] - (a + b * (xs[i] - xm));
    const mad = median(Array.from(r, Math.abs)) + 0.3;
    for (let i = 0; i < n; i++) ws[i] = Math.abs(r[i]) <= 3 * mad ? ws[i] : 0;
  }
  let num = 0, den = 0; for (let i = 0; i < n; i++) { const q = Math.max(ws[i], 1e-9); num += q * r[i] * r[i]; den += q; }
  return [a, b, xm, Math.sqrt(num / den)];
}
const yat = (l, x) => l.y0 + l.b * (x - l.xm);
function linesFromProb(P, off, h, w, { thr = 0.25, minlen = null, tol = 2.5, step = 2, maxslope = 0.6 } = {}) {
  minlen = minlen || 0.08 * w;
  const trs = track(ridgePoints(P, off, h, w, thr, step), w, tol).filter(t => t.x[t.x.length - 1] - t.x[0] >= 0.5 * minlen);
  const segs = [];
  for (const t of trs) {
    const [y0, b, xm, rms] = fitLine(t.x, t.y, t.s); if (Math.abs(b) > maxslope) continue;
    segs.push({ y0, b, xm, x0: t.x[0], x1: t.x[t.x.length - 1], score: sum(t.s) * step, n: t.x.length, rms, X: t.x.slice(), Y: t.y.slice(), S: t.s.slice() });
  }
  segs.sort((p, q) => q.score - p.score);
  const merged = [];
  for (const s of segs) {
    let hit = null;
    for (const m of merged) {
      const ovl = Math.min(m.x1, s.x1) > Math.max(m.x0, s.x0);
      const xmid = ovl ? 0.5 * (Math.max(m.x0, s.x0) + Math.min(m.x1, s.x1)) : 0.5 * ((m.x1 < s.x0 ? m.x1 : m.x0) + (m.x1 < s.x0 ? s.x0 : s.x1));
      const dy = Math.abs((m.y0 + m.b * (xmid - m.xm)) - (s.y0 + s.b * (xmid - s.xm)));
      const ov = Math.min(m.x1, s.x1) - Math.max(m.x0, s.x0), mn = Math.min(s.x1 - s.x0, m.x1 - m.x0);
      if (dy <= tol && Math.abs(m.b - s.b) <= 0.04 + 2 * tol / Math.max(20, mn) && ov < 0.5 * mn) { hit = m; break; }
    }
    if (hit === null) merged.push(s);
    else {
      hit.X.push(...s.X); hit.Y.push(...s.Y); hit.S.push(...s.S);
      [hit.y0, hit.b, hit.xm, hit.rms] = fitLine(hit.X, hit.Y, hit.S);
      hit.x0 = Math.min(hit.x0, s.x0); hit.x1 = Math.max(hit.x1, s.x1); hit.score += s.score; hit.n += s.n;
    }
  }
  const out = [];
  for (const m of merged) { if (m.x1 - m.x0 < minlen) continue; m.cov = m.n * step / Math.max(1, m.x1 - m.x0 + step); m.mean = sum(m.S) / m.S.length; out.push(m); }
  return out;
}
function solveAbc(ns, ys) {           // y(n) = (a n + b)/(c n + 1) 최소제곱 (선형화)
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], v = [0, 0, 0];
  for (let i = 0; i < ns.length; i++) { const r = [ns[i], 1, -ns[i] * ys[i]]; for (let a = 0; a < 3; a++) { v[a] += r[a] * ys[i]; for (let b = 0; b < 3; b++) M[a][b] += r[a] * r[b]; } }
  const A = M.map((r, i) => r.concat([v[i]]));
  for (let c = 0; c < 3; c++) { let p = c; for (let r = c + 1; r < 3; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r; [A[c], A[p]] = [A[p], A[c]];
    if (Math.abs(A[c][c]) < 1e-12) return null; for (let r = 0; r < 3; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k < 4; k++) A[r][k] -= f * A[c][k]; } }
  return [A[0][3] / A[0][0], A[1][3] / A[1][1], A[2][3] / A[2][2]];
}
function staircase(lines, xc, H, minlines = 4, tolk = 0.22, tauK = 0.35) {
  const L = lines.slice().sort((p, q) => yat(q, xc) - yat(p, xc)), Y = L.map(l => yat(l, xc)), N = L.length;
  if (N < minlines) return null;
  const Wt = L.map(l => l.score), ref = median(Wt.slice().sort((a, b) => b - a).slice(0, 5)), tau = tauK * ref, Wc = Wt.map(v => Math.min(v, 1.5 * ref));
  let best = null;
  const strong = []; for (let i = 0; i < N; i++) if (Wt[i] >= 0.5 * tau) strong.push(i);
  const nearest = yp => { let q = 0, dq = Infinity; for (let t = 0; t < N; t++) { const d = Math.abs(Y[t] - yp); if (d < dq) { dq = d; q = t; } } return q; };
  const sameMap = (A, B) => A.size === B.size && [...A].every(([k, v]) => B.get(k) === v);
  for (let ii = 0; ii < strong.length; ii++) for (let jj = ii + 1; jj < Math.min(strong.length, ii + 4); jj++) for (let kk = jj + 1; kk < Math.min(strong.length, jj + 4); kk++) {
    const i = strong[ii], j = strong[jj], k = strong[kk];
    for (const d1 of [1, 2]) for (const d2 of [1, 2]) {
      let m = solveAbc([0, d1, d1 + d2], [Y[i], Y[j], Y[k]]); if (m === null) continue;
      let got = new Map([[0, i], [d1, j], [d1 + d2, k]]);
      for (let it = 0; it < 3; it++) {
        const [a, b, c] = m, f = n => (a * n + b) / (c * n + 1), nw = new Map();
        for (const dirn of [1, -1]) {
          let miss = 0, n = dirn === 1 ? 0 : -1;
          while (Math.abs(n) < 40) {
            if (c * n + 1 <= 0.05 || c * (n - 1) + 1 <= 0.05) break;
            const yp = f(n), g = Math.abs(f(n) - f(n - 1));
            if (!(0 <= yp && yp < H) || g < 1.5) break;
            const q = nearest(yp);
            if (Math.abs(Y[q] - yp) <= tolk * g && ![...nw.values()].includes(q)) { nw.set(n, q); miss = 0; }
            else { miss++; if (miss >= 2) break; }
            n += dirn;
          }
        }
        if (nw.size < 3) break;
        const ns = [...nw.keys()].sort((p, q) => p - q), m2 = solveAbc(ns, ns.map(n => Y[nw.get(n)]));
        if (m2 === null) break;
        const same = sameMap(nw, got); got = nw; m = m2;
        if (same) break;
      }
      if (got.size < minlines) continue;
      const [a, b, c] = m; if (!(c > -0.01)) continue;
      const ns = [...got.keys()].sort((p, q) => p - q), lo = ns[0], hi = ns[ns.length - 1], holes = (hi - lo + 1) - ns.length;
      const used = new Set(got.values()), ylo = Y[got.get(hi)], yhi = Y[got.get(lo)];
      let extra = 0; for (let t = 0; t < N; t++) if (!used.has(t) && ylo < Y[t] && Y[t] < yhi) extra += Wc[t];
      const f = n => (a * n + b) / (c * n + 1);
      let res2 = 0; for (const n of ns) { const g = Math.min(Math.abs(f(n) - f(n - 1)), Math.abs(f(n + 1) - f(n))); res2 += Math.min(1, (Math.abs(Y[got.get(n)] - f(n)) / (tolk * g)) ** 2); }
      const sc = sum(ns.map(n => Wc[got.get(n)] - tau)) - tau * holes - EXTRA_K * extra - RES_K * ref * res2;
      if (best === null || sc > best[0]) best = [sc, new Map(got), [a, b, c]];
    }
  }
  if (best === null) return null;
  const got = best[1], [a, b, c] = best[2], ns = [...got.keys()].sort((p, q) => p - q), lo = ns[0], hi = ns[ns.length - 1], f = n => (a * n + b) / (c * n + 1);
  const seq = []; for (let n = lo; n <= hi; n++) seq.push({ n: n - lo, y: got.has(n) ? Y[got.get(n)] : f(n), line: got.has(n) ? L[got.get(n)] : null, pred: f(n) });
  return seq;
}

// ── exp_det.det_T: 확률 지도 → 크기 T 의 앞 모서리(c=0)·안쪽 모서리(c=1) 직선 (원본 좌표) ──
function linesOfMap(pm, H, T) {
  const k = pm.h / H, out = [];
  for (const c of [0, 1]) {
    let ls = linesFromProb(pm.p, c * pm.h * pm.w, pm.h, pm.w, { tol: 2.5 + (T / 512 - 1) * 1.0 });
    if (ls.length) {
      const lens = ls.map(l => l.x1 - l.x0).sort((a, b) => b - a), ref = median(lens.slice(0, 5)), sl = median(ls.filter(l => l.x1 - l.x0 >= 0.5 * ref).map(l => l.b));
      ls = ls.filter(l => l.x1 - l.x0 >= 0.3 * ref && Math.abs(l.b - sl) <= 0.1);
    }
    for (const l of ls) out.push({ c, x1: l.x0 / k, y1: yat(l, l.x0) / k, x2: l.x1 / k, y2: yat(l, l.x1) / k, score: l.score / k });
  }
  return out;
}
async function detect(rgb, W, H, ch, run512, sizes = SIZES, onProg) {
  const total = sizes.reduce((s, T) => s + tileCount(W, H, T), 0); let base = 0; const dets = {};
  for (const T of sizes) {
    const n = tileCount(W, H, T);
    const pm = await tiled(rgb, W, H, ch, T, run512, (d) => onProg && onProg(base + d, total, T));
    base += n; dets[T] = linesOfMap(pm, H, T);
  }
  return dets;
}

// ── riser_v3 ─────────────────────────────────────────
function seg(l) { const b = (l.y2 - l.y1) / ((l.x2 - l.x1) || 1); return { x0: Math.min(l.x1, l.x2), x1: Math.max(l.x1, l.x2), b, xm: l.x1, y0: l.y1, score: l.score ?? 1.0, c: l.c }; }
function theil(ns, v) { const sl = []; for (let i = 0; i < ns.length; i++) for (let j = i + 1; j < ns.length; j++) sl.push((v[j] - v[i]) / (ns[j] - ns[i])); const b1 = median(sl); return [median(ns.map((n, i) => v[i] - b1 * n)), b1]; }
function consensus(dets, H, c, k = 2) {
  const nT = Object.keys(dets).length; k = Math.min(nT, Math.max(k, Math.floor((nT + 1) / 2))); const tol = 0.003 * H;
  const items = []; for (const T of Object.keys(dets)) for (const l of dets[T]) if (l.c === c) items.push([T, seg(l)]);
  items.sort((p, q) => (q[1].x1 - q[1].x0) - (p[1].x1 - p[1].x0));
  const cl = [];
  for (const [T, l] of items) {
    let hit = null;
    for (const q of cl) { const r = q.rep, lo = Math.max(r.x0, l.x0), hi = Math.min(r.x1, l.x1);
      if (hi - lo < 0.5 * Math.min(r.x1 - r.x0, l.x1 - l.x0)) continue;
      const xm = (lo + hi) / 2; if (Math.abs(yat(r, xm) - yat(l, xm)) <= tol && Math.abs(r.b - l.b) <= 0.03) { hit = q; break; } }
    if (hit === null) cl.push({ rep: l, mem: [[T, l]] }); else hit.mem.push([T, l]);
  }
  const out = [];
  for (const q of cl) {
    if (new Set(q.mem.map(m => m[0])).size < k) continue;
    const x0 = median(q.mem.map(m => m[1].x0)), x1 = median(q.mem.map(m => m[1].x1)), y0 = median(q.mem.map(m => yat(m[1], x0))), y1 = median(q.mem.map(m => yat(m[1], x1)));
    out.push({ x0, x1, b: (y1 - y0) / ((x1 - x0) || 1), xm: x0, y0, score: x1 - x0, c, n: q.mem.length });
  }
  return out;
}
function numberSteps(noses, W, H) {
  if (!noses.length) return {};
  const ref = median(noses.map(l => l.x1 - l.x0).sort((a, b) => b - a).slice(0, 5)), ls = noses.filter(l => l.x1 - l.x0 >= 0.35 * ref);
  const xc = median(ls.map(l => (l.x0 + l.x1) / 2));
  const cand = ls.map(l => Object.assign({}, l, { y0: yat(l, xc), xm: xc }));
  const r = cand.length >= 4 ? staircase(cand, xc, H) : null;
  const seq = r === null ? cand.slice().sort((p, q) => q.y0 - p.y0).map((l, i) => ({ n: i, line: l })) : r;
  const out = {}; for (const s of seq) if (s.line !== null) out[s.n + 1] = s.line;
  return out;
}
const keysOf = o => Object.keys(o).map(Number).sort((a, b) => a - b);
function borders(noses) {
  const ks = keysOf(noses), out = {};
  if (ks.length < 4) { for (const k of ks) out[k] = [noses[k].x0, noses[k].x1]; return out; }
  const ym = ks.map(k => yat(noses[k], (noses[k].x0 + noses[k].x1) / 2));
  const [a0, a1] = theil(ym, ks.map(k => noses[k].x0)), [c0, c1] = theil(ym, ks.map(k => noses[k].x1));
  ks.forEach((k, i) => { const y = ym[i], l = noses[k], w = (c0 + c1 * y) - (a0 + a1 * y);
    out[k] = [Math.abs(l.x0 - (a0 + a1 * y)) <= 0.08 * w ? l.x0 : a0 + a1 * y, Math.abs(l.x1 - (c0 + c1 * y)) <= 0.08 * w ? l.x1 : c0 + c1 * y]; });
  return out;
}
// 한 크기의 선 → 앞 모서리 짝짓기 (measure_one 앞부분과 같음)
function matchNoses(noses, dn, H) {
  const ks = keysOf(noses), mine = {}, used = new Set();
  for (const k of ks) {
    const h = noses[k], xm = (h.x0 + h.x1) / 2, y = yat(h, xm);
    const gs = [k - 1, k + 1].filter(j => j in noses).map(j => Math.abs(yat(noses[j], xm) - y)), g = gs.length ? Math.min(...gs) : 0.05 * H;
    const cj = []; dn.forEach((d, j) => { if (!used.has(j) && d.x0 - 5 <= xm && xm <= d.x1 + 5 && Math.abs(yat(d, xm) - y) <= 0.25 * g) cj.push(j); });
    if (cj.length) { const mx = Math.max(...cj.map(j => dn[j].x1 - dn[j].x0)); let best = cj[0], bv = Infinity;
      for (const j of cj) { const v = Math.abs(yat(dn[j], xm) - y) / g + 0.1 * (1 - (dn[j].x1 - dn[j].x0) / mx); if (v < bv) { bv = v; best = j; } }
      used.add(best); mine[k] = dn[best]; }
  }
  return mine;
}
function measureOne(noses, det, W, H, pos = POS, minR = 0.0) {
  const dn = det.filter(l => l.c === 0).map(seg), inner = det.filter(l => l.c === 1).map(seg), ks = keysOf(noses), mine = matchNoses(noses, dn, H);
  const C = {}; for (const [p] of pos) C[p] = new Map(); const bd = borders(noses);
  for (const k of ks) {
    const ln = mine[k] || noses[k];
    for (const [p, t] of pos) {
      const x = bd[k][0] + t * (bd[k][1] - bd[k][0]);
      if (!(ln.x0 - 0.05 * W <= x && x <= ln.x1 + 0.05 * W)) continue;
      const yn = yat(ln, x), lo = mine[k - 1] || noses[k - 1], yb = lo ? yat(lo, x) : null, up = mine[k + 1] || noses[k + 1];
      const g = yb !== null ? yb - yn : (up ? (yn - yat(up, x)) * 1.35 : null);
      if (g === null || g <= 3) continue;
      const cs = [];
      for (const i of inner) { const e = 0.15 * (i.x1 - i.x0), yi = yat(i, x);
        if (i.x0 - e <= x && x <= i.x1 + e && yn + 0.15 * g < yi && yi < (yb !== null ? yb - 0.03 * g : Math.min(H, yn + 1.3 * g))) cs.push(yi - yn); }
      if (cs.length) C[p].set(k, cs.sort((a, b) => a - b));
    }
  }
  const out = new Map();
  for (const [p] of pos) {
    const one = [...C[p].entries()].filter(([, c]) => c.length === 1).map(([k]) => k).sort((a, b) => a - b), R = new Map(one.map(k => [k, C[p].get(k)[0]]));
    if (one.length >= 4) { const [b0, b1] = theil(one, one.map(k => 1 / R.get(k)));
      for (const [k, c] of C[p]) if (c.length > 1 && b0 + b1 * k > 0) { const tgt = 1 / (b0 + b1 * k); let bv = c[0], bd2 = Infinity; for (const v of c) { const d = Math.abs(v - tgt); if (d < bd2) { bd2 = d; bv = v; } } R.set(k, bv); } }
    else for (const [k, c] of C[p]) if (c.length > 1) R.set(k, c[0]);
    const kk = [...R.keys()].sort((a, b) => a - b); let big = kk.filter(k => R.get(k) / H >= minR);
    if (big.length < 4) big = kk; if (big.length < 4) continue;
    const [b0, b1] = theil(big, big.map(k => 1 / R.get(k))), dev = new Map(kk.map(k => [k, R.get(k) * (b0 + b1 * k) - 1]));
    if (median(big.map(k => Math.abs(dev.get(k)))) > 0.05) continue;
    for (const k of kk) out.set(`${k}${p}`, [dev.get(k), R.get(k) / H]);
  }
  return out;
}
function run(dets, W, H, { pos = POS, k = 2, lim = LIM, minR = MIN_R, floorRule = true } = {}) {
  let noses = numberSteps(consensus(dets, H, 0), W, H); const acc = new Map();
  let floorDropped = false;
  if (floorRule && Object.keys(noses).length >= 4 && [1, 2, 3].every(j => j in noses)) {
    // 맨 아래 간격이 그 위 간격보다 작으면 맨 아래 줄은 바닥 선 → 번호에서만 뺌
    const xm = (noses[2].x0 + noses[2].x1) / 2, g1 = yat(noses[1], xm) - yat(noses[2], xm), g2 = yat(noses[2], xm) - yat(noses[3], xm);
    if (g1 < 0.9 * g2) { const n2 = {}; for (const kk of keysOf(noses)) if (kk > 1) n2[kk - 1] = noses[kk]; noses = n2; floorDropped = true; }
  }
  for (const T of Object.keys(dets)) for (const [key, v] of measureOne(noses, dets[T], W, H, pos, minR)) { if (!acc.has(key)) acc.set(key, []); acc.get(key).push(v); }
  const kk = Math.min(k, Object.keys(dets).length), cells = {};
  for (const [key, v] of acc) { if (v.length < kk) continue; const pct = median(v.map(x => x[0])), rf = median(v.map(x => x[1])); cells[key] = { pct, mm: pct * STD_RISER_MM, rfrac: rf, n: v.length, ok: rf >= minR }; }
  const steps = {};
  for (const s of keysOf(noses)) { const v = pos.map(([p]) => cells[`${s}${p}`]).filter(c => c && c.ok); steps[s] = !v.length ? '확인 안 됨' : (v.some(c => Math.abs(c.pct) >= lim) ? '이상' : '정상'); }
  return { noses, cells, steps, borders: borders(noses), floorDropped };
}

// ── 위에서 찍은 사진(디딤폭) — 참고값만. 판정에 쓰지 않음 ──
// 이웃 앞 모서리 사이 간격(크기마다 짝지은 선) → 원근 추세(1/√간격 이 번호에 직선) 대비 비율, 크기들의 중앙값
function runTop(dets, W, H, { pos = POS } = {}) {
  const noses = numberSteps(consensus(dets, H, 0), W, H), ks = keysOf(noses), bd = borders(noses), acc = new Map();
  for (const T of Object.keys(dets)) {
    const mine = matchNoses(noses, dets[T].filter(l => l.c === 0).map(seg), H);
    for (const [p, t] of pos) {
      const G = new Map();
      for (const k of ks) { if (!((k + 1) in noses)) continue; const a = mine[k] || noses[k], b = mine[k + 1] || noses[k + 1], x = bd[k][0] + t * (bd[k][1] - bd[k][0]), g = yat(a, x) - yat(b, x); if (g > 3) G.set(k, g); }
      const kk = [...G.keys()].sort((a, b) => a - b); if (kk.length < 4) continue;
      const [b0, b1] = theil(kk, kk.map(k => 1 / Math.sqrt(G.get(k))));
      for (const k of kk) { const e = b0 + b1 * k; if (e <= 0) continue; const key = `${k}${p}`; if (!acc.has(key)) acc.set(key, []); acc.get(key).push(G.get(k) * e * e - 1); }
    }
  }
  const tread = {}; for (const [key, v] of acc) if (v.length >= Math.min(2, Object.keys(dets).length)) tread[key] = { pct: median(v), n: v.length };
  return { noses, tread, borders: bd };
}

G.RiserV3 = { SIZES, LIM, MIN_R, POS, STD_RISER_MM, median, pyRound, resizeLanczos, tiled, tileCount, linesFromProb, linesOfMap, staircase, detect, consensus, numberSteps, borders, measureOne, run, runTop, yat, seg };
})(typeof self !== 'undefined' ? self : globalThis);
