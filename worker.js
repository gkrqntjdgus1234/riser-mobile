// Riser 모바일 — AI 계산 워커. line_cnn v3 (ONNX) + riser_v3.js (판정 v3.1)
// 계산 장치: WebGPU 가 되고, CPU 계산과 결과가 같으면(시험 입력으로 확인) GPU, 아니면 CPU(wasm, 가능하면 여러 스레드)
self.importScripts('ort/ort.webgpu.min.js', 'riser_v3.js');
const R = self.RiserV3, base = new URL('./', self.location.href).href;
ort.env.wasm.wasmPaths = base + 'ort/';
let threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (self.navigator.hardwareConcurrency || 2) - 1)) : 1;   // 여러 스레드는 교차 출처 격리(coi-serviceworker)일 때만
let cpu = null, gpu = null, useGpu = false, gpuDiff = null, queue = Promise.resolve();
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
        out.ms = performance.now() - t0; return out;
      });
      return post(r);
    }
  } catch (err) { post({ type: 'error', id: m.id, where: m.type, message: String(err && err.message || err) }); }
};
