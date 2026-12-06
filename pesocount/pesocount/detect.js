// Detection helpers for YOLOv8 / YOLO11 ONNX models.
// Pure functions (no DOM) so they can be unit tested in Node.

/**
 * Read the class names that Ultralytics stores inside an exported ONNX file (metadata "names":
 * "{0: '1000_Pesos', 1: '100_Pesos', ...}"). Returns an array, or null when the file has none.
 * It sits at the end of the file, so only the last bytes are searched first.
 */
export function parseModelNames(bytes) {
  const dec = new TextDecoder("latin1");
  const text = (from) => dec.decode(bytes.subarray(from));
  for (const from of [Math.max(0, bytes.length - 32768), 0]) {
    const m = /\{\s*0\s*:\s*['"][^}]*\}/.exec(text(from));
    if (!m) continue;
    const out = [];
    for (const e of m[0].matchAll(/(\d+)\s*:\s*(?:'([^']*)'|"([^"]*)")/g)) out[+e[1]] = e[2] ?? e[3];
    if (out.length && out.every((n) => typeof n === "string")) return out;
  }
  return null;
}

/** Compute letterbox scale and padding to fit a (w x h) frame into a square of `size`. */
export function letterboxParams(w, h, size) {
  const scale = Math.min(size / w, size / h);
  const newW = Math.round(w * scale);
  const newH = Math.round(h * scale);
  const padX = Math.floor((size - newW) / 2);
  const padY = Math.floor((size - newH) / 2);
  return { scale, newW, newH, padX, padY, size };
}

/** RGBA ImageData (size x size) -> Float32 CHW tensor data, values 0..1. */
export function rgbaToChw(rgba, size) {
  const n = size * size;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[i * 4] / 255;
    out[n + i] = rgba[i * 4 + 1] / 255;
    out[2 * n + i] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

/**
 * Brightness of the picture area (not the grey letterbox bars). Samples every `step` pixels.
 * Returns { mean: 0-255 average brightness, blown: share of nearly-white pixels }.
 */
export function lightStats(rgba, size, lb, step = 4) {
  let sum = 0, blown = 0, n = 0;
  const y0 = lb.padY, y1 = Math.min(size, lb.padY + lb.newH);
  const x0 = lb.padX, x1 = Math.min(size, lb.padX + lb.newW);
  for (let y = y0; y < y1; y += step) {
    for (let x = x0; x < x1; x += step) {
      const i = (y * size + x) * 4;
      const l = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
      sum += l;
      if (l >= 245) blown++;
      n++;
    }
  }
  return n ? { mean: sum / n, blown: blown / n } : { mean: 128, blown: 0 };
}

/**
 * Decode raw YOLO output into detections in ORIGINAL frame pixels.
 * data: Float32Array, dims: output dims. Supports [1, 4+nc, N] (Ultralytics default)
 * and the transposed [1, N, 4+nc].
 */
export function decodeYolo(data, dims, lb, frameW, frameH, minConf) {
  let channels, count, transposed;
  if (dims.length === 3 && dims[1] < dims[2]) {
    channels = dims[1]; count = dims[2]; transposed = false;
  } else {
    channels = dims[2]; count = dims[1]; transposed = true;
  }
  const nc = channels - 4;
  const dets = [];
  const at = (c, i) => (transposed ? data[i * channels + c] : data[c * count + i]);

  for (let i = 0; i < count; i++) {
    let best = -1, bestScore = 0;
    for (let c = 0; c < nc; c++) {
      const s = at(4 + c, i);
      if (s > bestScore) { bestScore = s; best = c; }
    }
    if (bestScore < minConf) continue;
    const cx = at(0, i), cy = at(1, i), bw = at(2, i), bh = at(3, i);
    // letterboxed coords -> original frame coords
    let x1 = (cx - bw / 2 - lb.padX) / lb.scale;
    let y1 = (cy - bh / 2 - lb.padY) / lb.scale;
    let x2 = (cx + bw / 2 - lb.padX) / lb.scale;
    let y2 = (cy + bh / 2 - lb.padY) / lb.scale;
    x1 = Math.max(0, Math.min(frameW, x1));
    y1 = Math.max(0, Math.min(frameH, y1));
    x2 = Math.max(0, Math.min(frameW, x2));
    y2 = Math.max(0, Math.min(frameH, y2));
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;
    dets.push({ x1, y1, x2, y2, score: bestScore, cls: best });
  }
  return dets;
}

export function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-9);
}

/** Class-agnostic NMS: one physical bill must never be counted twice. */
export function nms(dets, iouThreshold) {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of sorted) {
    if (keep.every((k) => iou(k, d) < iouThreshold)) keep.push(d);
  }
  return keep;
}

/** Wraps an onnxruntime-web session. `ort` is passed in so this file stays DOM/Node neutral. */
export class Detector {
  constructor(ort, config) {
    this.ort = ort;
    this.config = config;
    this.session = null;
    this.canvas = null;
    this.ctx = null;
  }

  async load(modelUrl) {
    const buf = await (await fetch(modelUrl)).arrayBuffer();
    this.modelNames = parseModelNames(new Uint8Array(buf));
    this.session = await this.ort.InferenceSession.create(buf, {
      executionProviders: ["wasm"],
    });
    // The model file knows its own input size. Trust it over config.js so a 416/640 mix-up can't break detection.
    const dim = this.session.inputMetadata?.[0]?.shape?.[2];
    this.inputSize = typeof dim === "number" && dim > 0 ? dim : this.config.inputSize;
    const size = this.inputSize;
    this.canvas = new OffscreenCanvas(size, size);
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    // The first run compiles the model's kernels and is much slower than the rest. Do it now, not on the first camera frame.
    const t0 = performance.now();
    const dummy = new this.ort.Tensor("float32", new Float32Array(3 * size * size).fill(0.45), [1, 3, size, size]);
    await this.session.run({ [this.session.inputNames[0]]: dummy });
    this.warmUpMs = performance.now() - t0;
  }

  /** Run detection on a video/canvas element. Returns { dets, ms }. */
  async detect(source, frameW, frameH) {
    const size = this.inputSize || this.config.inputSize;
    const lb = letterboxParams(frameW, frameH, size);
    const t0 = performance.now();

    this.ctx.fillStyle = "rgb(114,114,114)";
    this.ctx.fillRect(0, 0, size, size);
    this.ctx.drawImage(source, 0, 0, frameW, frameH, lb.padX, lb.padY, lb.newW, lb.newH);
    const rgba = this.ctx.getImageData(0, 0, size, size).data;
    const light = lightStats(rgba, size, lb);

    const tensor = new this.ort.Tensor("float32", rgbaToChw(rgba, size), [1, 3, size, size]);
    const tInfer = performance.now();
    const out = await this.session.run({ [this.session.inputNames[0]]: tensor });
    const infMs = performance.now() - tInfer;
    const o = out[this.session.outputNames[0]];

    const raw = decodeYolo(o.data, o.dims, lb, frameW, frameH, this.config.uncertainThreshold);
    const dets = nms(raw, this.config.nmsIou);
    const nc = Math.min(o.dims[1], o.dims[2]) - 4;   // number of classes the model was trained with
    return { dets, ms: performance.now() - t0, nc, light, preMs: tInfer - t0, infMs };
  }
}
