// Riser 모바일 — AI 계산 워커. line_cnn v3 (ONNX) + riser_v3.js (판정 v3.1) + damage_v1 (파손, 참고)
// 계산 장치: WebGPU 가 되고, CPU 계산과 결과가 같으면(시험 입력으로 확인) GPU, 아니면 CPU(wasm, 가능하면 여러 스레드)
self.importScripts('ort/ort.webgpu.min.js', 'riser_v3.js');
const R = self.RiserV3, base = new URL('./', self.location.href).href;
ort.env.wasm.wasmPaths = base + 'ort/';
let threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (self.navigator.hardwareConcurrency || 2) - 1)) : 1;   // 여러 스레드는 교차 출처 격리(coi-serviceworker)일 때만
let cpu = null, gpu = null, useGpu = false, gpuDiff = null, queue = Promise.resolve();
let dmg = null, dmgP = null, dmgErr = null;
const post = (m, t) => self.postMessage(m, t || []);

function run512With(sess) {
  return async x => (await sess.run({ image: new ort.Tensor('float32', x, [1, 3, 512, 512]) })).logit.data;
}
const serial = f => { const p = queue.then(f, f); queue = p.catch(() => {}); return p; };   // 한 번에 하나씩

async function init(m) {
  if (m.threads && self.crossOriginIsolated) threads = Math.max(1, Math.min(8, m.threads | 0));
  ort.env.wasm.numThreads = threads;
  if (m.noGpu) self.__noGpu = true;
  const res = await fetch(base + 'model/line_cnn_v3.onnx');
  if (!res.ok) throw new Error('모델 파일을 받지 못했습니다 (' + res.status + ')');
  const total = +res.headers.get('content-length') || 7773510, rd = res.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; post({ type: 'load', got, total }); }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  cpu = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
  if (self.navigator.gpu && !self.__noGpu) {
    try {
      gpu = await ort.InferenceSession.create(buf, { executionProviders: ['webgpu'] });
      // 시험 입력(정해진 무늬)으로 GPU 와 CPU 결과 비교 → 확률 차이가 0.01 보다 작으면 GPU 사용
      const S = 512, x = new Float32Array(3 * S * S);
      for (let i = 0; i < S * S; i++) { const yy = (i / S) | 0, xx = i % S; const v = ((Math.sin(xx * 0.05) + Math.sin(yy * 0.11 + xx * 0.013) + ((yy >> 5) % 2)) / 3); x[i] = v * 0.5; x[S * S + i] = v * 0.45 - 0.05; x[2 * S * S + i] = v * 0.4 - 0.1; }
      const a = await run512With(cpu)(x), b = await run512With(gpu)(x); let mx = 0;
      for (let i = 0; i < a.length; i++) { const d = Math.abs(1 / (1 + Math.exp(-a[i])) - 1 / (1 + Math.exp(-b[i]))); if (d > mx) mx = d; }
      gpuDiff = mx; useGpu = mx < 0.01;
    } catch (e) { gpu = null; useGpu = false; }
  }
  post({ type: 'ready', ep: useGpu ? 'GPU' : 'CPU', threads, gpuDiff });
  dmgP = loadDamage();   // 선 찾기가 준비된 뒤 파손 모델을 뒤에서 받음 (기다리지 않음)
}

// ── 파손(박락) — riser/damage.py 와 같은 계산 ──
// 사진 전체를 512×512 로 늘림(PIL BILINEAR, 비율 무시) → 128px 4×4 = 16칸 → resnet18 → 박락 확률, 가장 높은 칸 ≥ 0.99 면 박락
// 입력 float32 [16,3,128,128] (0~1 → ImageNet 평균·표준편차), 출력 logits [16,2] (0 = 정상, 1 = 박락). 항상 CPU 로 계산 (PC 와 같은 숫자)
const D_MEAN = [0.485, 0.456, 0.406], D_STD = [0.229, 0.224, 0.225], D_TH = 0.99;
async function loadDamage() {
  try {
    const res = await fetch(base + 'model/damage_v1.onnx');
    if (!res.ok) throw new Error('파손 모델 파일을 받지 못했습니다 (' + res.status + ')');
    const total = +res.headers.get('content-length') || 44700649, rd = res.body.getReader(), parts = []; let got = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; post({ type: 'dload', got, total }); }
    const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
    dmg = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
    post({ type: 'dready' });
  } catch (e) { dmgErr = String(e && e.message || e); post({ type: 'dfail', message: dmgErr }); }
}
// 계단 범위: 찾은 앞 모서리(+ 안쪽 모서리) 끝점들의 볼록 껍질. 앞 모서리 3개 이상이 사진 높이의 20% 이상에 걸쳐 있을 때만(계단 전체가 찍힌 사진). 위로 단 간격의 절반, 아래로 1/4 만큼 넓힘 (맨 위·아래 단 모서리까지 들어오게)
function hull(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]); if (p.length < 3) return p;
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.slice().reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
const inPoly = (poly, x, y) => { let c = false; for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) { const [xi, yi] = poly[i], [xj, yj] = poly[j]; if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c; } return c; };
function stairRegion(noses, inner, W, H) {
  const ns = Object.values(noses); if (ns.length < 3) return null;
  const mids = ns.map(l => (l[1] + l[3]) / 2).sort((a, b) => a - b), gaps = [];
  if (mids[mids.length - 1] - mids[0] < 0.2 * H) return null;   // 모서리가 한데 몰려 있으면(근접 사진, 띠 무늬) 계단 전체 사진이 아님 → 사진 전체로 봄
  for (let i = 1; i < mids.length; i++) gaps.push(mids[i] - mids[i - 1]);
  const g = R.median(gaps), pts = [];
  for (const l of ns.concat(inner || [])) for (const [x, y] of [[l[0], l[1]], [l[2], l[3]]]) { pts.push([x, y - 0.5 * g], [x, y + 0.25 * g]); }
  const poly = hull(pts.map(([x, y]) => [Math.min(W, Math.max(0, x)), Math.min(H, Math.max(0, y))]));
  const xs = poly.map(q => q[0]), ys = poly.map(q => q[1]), box = [Math.floor(Math.min(...xs)), Math.floor(Math.min(...ys)), Math.ceil(Math.max(...xs)), Math.ceil(Math.max(...ys))];
  if (box[2] - box[0] < 64 || box[3] - box[1] < 64) return null;
  return { poly, box };
}
// 계단 범위(사각형)만 잘라 damage.py 와 같은 계산(512×512 로 늘림 → 4×4 칸 → 칸마다 박락 확률).
// 칸의 절반 이상이 계단 껍질 밖이면 그 칸은 판정에서 뺌 (벽·난간·바닥만 찍힌 칸)
async function judgeDamage(src, W, H, noses, inner) {
  // 계단 선을 못 찾으면(모서리 근접 사진 등) damage.py 처럼 사진 전체로 봄
  const reg = stairRegion(noses, inner, W, H) || { box: [0, 0, W, H], poly: null };
  const [bx0, by0, bx1, by1] = reg.box, cw = bx1 - bx0, ch = by1 - by0, crop = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) crop.set(src.subarray(((by0 + y) * W + bx0) * 4, ((by0 + y) * W + bx1) * 4), y * cw * 4);
  const im = R.resizeBilinear(crop, cw, ch, 4, 512, 512), T = 128, x = new Float32Array(16 * 3 * T * T);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) { const t = r * 4 + c;
    for (let k = 0; k < 3; k++) for (let yy = 0; yy < T; yy++) for (let xx = 0; xx < T; xx++)
      x[((t * 3 + k) * T + yy) * T + xx] = (im[((r * T + yy) * 512 + c * T + xx) * 3 + k] / 255 - D_MEAN[k]) / D_STD[k]; }
  const o = await dmg.run({ [dmg.inputNames[0]]: new ort.Tensor('float32', x, [16, 3, T, T]) }), lg = o[dmg.outputNames[0]].data, grid = [], valid = [];
  for (let t = 0; t < 16; t++) {
    const a = lg[2 * t], b = lg[2 * t + 1], m = Math.max(a, b); grid.push(Math.exp(b - m) / (Math.exp(a - m) + Math.exp(b - m)));
    let inside = 0; const r = Math.floor(t / 4), c = t % 4;
    if (reg.poly) for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) if (inPoly(reg.poly, bx0 + (c + (j + 0.5) / 8) * cw / 4, by0 + (r + (i + 0.5) / 8) * ch / 4)) inside++;
    valid.push(!reg.poly || inside >= 32);
  }
  const vp = grid.filter((p, i) => valid[i]), pmax = vp.length ? Math.max(...vp) : 0;
  return { grid, valid, box: reg.box, poly: reg.poly, pmax, thresh: D_TH, label: pmax >= D_TH ? '박락' : '없음', model: 'damage_v1', scope: reg.poly ? 'stairs' : 'whole' };
}

self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === 'init') return await init(m);
    const sess = useGpu ? gpu : cpu, run512 = run512With(sess);
    if (m.type === 'live') {
      // 미리보기: 화면을 512 한 장으로 (cnnx.whole 과 같은 방식). 선 위치는 거칠어서 판정에 쓰지 않음
      const r = await serial(async () => {
        const t0 = performance.now(), S = 512, { w, h, W, H } = m, src = new Uint8ClampedArray(m.rgba), ox = (S - w) >> 1, oy = (S - h) >> 1, x = new Float32Array(3 * S * S).fill(-0.5);
        for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) { const p = (yy * w + xx) * 4, q = (yy + oy) * S + xx + ox; x[q] = src[p] / 255 - 0.5; x[S * S + q] = src[p + 1] / 255 - 0.5; x[2 * S * S + q] = src[p + 2] / 255 - 0.5; }
        const lg = await run512(x), p = new Float32Array(2 * h * w);
        for (let c = 0; c < 2; c++) for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) p[c * h * w + yy * w + xx] = 1 / (1 + Math.exp(-lg[c * S * S + (yy + oy) * S + xx + ox]));
        const lines = R.linesOfMap({ p, w, h }, H, 512), res = m.mode === 'top' ? R.runTop({ 512: lines }, W, H) : R.run({ 512: lines }, W, H);
        const noses = {}; for (const [s, l] of Object.entries(res.noses)) noses[s] = [l.x0, R.yat(l, l.x0), l.x1, R.yat(l, l.x1)];
        const judgeable = Object.values(res.steps).filter(v => v !== '확인 안 됨').length;
        const slopes = lines.filter(l => l.c === 0).map(l => Math.atan2(l.y2 - l.y1, l.x2 - l.x1) * 180 / Math.PI);
        return { type: 'live', W, H, noses, inner: lines.filter(l => l.c === 1).map(l => [l.x1, l.y1, l.x2, l.y2]), nNose: Object.keys(noses).length, judgeable, tilt: slopes.length ? R.median(slopes) : NaN, ms: performance.now() - t0 };
      });
      return post(r);
    }
    if (m.type === 'shot') {
      const r = await serial(async () => {
        const t0 = performance.now(), { W, H } = m, src = new Uint8ClampedArray(m.rgba);
        const dets = await R.detect(src, W, H, 4, run512, R.SIZES, (d, n, T) => post({ type: 'prog', id: m.id, d, n, T }));
        const pack = l => [l.x0, R.yat(l, l.x0), l.x1, R.yat(l, l.x1)], out = { type: 'shot', id: m.id, mode: m.mode, W, H, ep: useGpu ? 'GPU' : 'CPU', threads };
        const f = m.mode === 'top' ? R.runTop(dets, W, H) : R.run(dets, W, H);
        out.noses = Object.fromEntries(Object.entries(f.noses).map(([s, l]) => [s, pack(l)])); out.cells = f.cells; out.steps = f.steps; out.borders = f.borders; out.floorDropped = !!f.floorDropped; out.version = R.VERSION;
        out.innerLines = m.mode === 'top' ? [] : R.consensus(dets, H, 1).map(pack);   // 안쪽 모서리(챌판 아래) — 결과 그림에 같이 그림
        out.inner = {}; for (const T of R.SIZES) out.inner[T] = dets[T].filter(l => l.c === 1).length;
        // 파손: 같은 사진(측정 범위)으로. 모델을 아직 받는 중이면 기다림
        try {
          if (!dmg && dmgP) { post({ type: 'stage', id: m.id, text: '파손 AI 받는 중… (처음 한 번만)' }); await dmgP; }
          if (dmg) { post({ type: 'stage', id: m.id, text: '파손(박락) 확인 중' }); const td = performance.now(); out.damage = await judgeDamage(src, W, H, out.noses, out.innerLines); out.damage.ms = performance.now() - td; }
          else out.damage = { error: dmgErr || '파손 모델이 없습니다' };
        } catch (e) { out.damage = { error: String(e && e.message || e) }; }
        out.ms = performance.now() - t0; return out;
      });
      return post(r);
    }
  } catch (err) { post({ type: 'error', id: m.id, where: m.type, message: String(err && err.message || err) }); }
};
