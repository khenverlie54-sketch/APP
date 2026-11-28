// Run with: node tests/test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { CONFIG } from "../config.js";
import { letterboxParams, decodeYolo, nms, iou, lightStats } from "../detect.js";
import { analyze, Tracker, resultText, guidanceText, classifyLight, LightMonitor } from "../logic.js";

const labels = JSON.parse(readFileSync(new URL("../model/labels.json", import.meta.url))).classes;
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log("ok -", name); };
const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

const W = 1280, H = 720;
const box = (cx, cy, w, h, cls, score) => ({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, cls, score });

// ---------- detect.js ----------
test("letterbox 1280x720 -> 640", () => {
  const lb = letterboxParams(W, H, 640);
  near(lb.scale, 0.5);
  assert.equal(lb.newW, 640); assert.equal(lb.newH, 360);
  assert.equal(lb.padX, 0); assert.equal(lb.padY, 140);
});

function makeOutput(realAnchors, nc, transposed) {
  // Real YOLO output has thousands of anchors (8400 at 640px), far more than channels. Pad with empty ones.
  const filler = Array.from({ length: 200 }, () => ({ cx: 320, cy: 320, w: 10, h: 10, cls: 0, score: 0.001 }));
  const anchors = [...realAnchors, ...filler];
  const N = anchors.length, C = 4 + nc;
  const data = new Float32Array(C * N);
  anchors.forEach((a, i) => {
    const vals = [a.cx, a.cy, a.w, a.h, ...Array.from({ length: nc }, (_, c) => (c === a.cls ? a.score : 0.01))];
    vals.forEach((v, c) => { data[transposed ? i * C + c : c * N + i] = v; });
  });
  return { data, dims: transposed ? [1, N, C] : [1, C, N] };
}

for (const transposed of [false, true]) {
  test(`decode maps letterboxed boxes to frame pixels (transposed=${transposed})`, () => {
    const lb = letterboxParams(W, H, 640);
    // box centred at frame (400, 300), size 200x100 -> letterboxed (200, 300+140-... ) computed below
    const fcx = 400, fcy = 300, fw = 200, fh = 100;
    const a = { cx: fcx * lb.scale + lb.padX, cy: fcy * lb.scale + lb.padY, w: fw * lb.scale, h: fh * lb.scale, cls: 2, score: 0.9 };
    const low = { cx: 50, cy: 50, w: 40, h: 40, cls: 1, score: 0.1 }; // below threshold
    const { data, dims } = makeOutput([a, low], 6, transposed);
    const dets = decodeYolo(data, dims, lb, W, H, 0.3);
    assert.equal(dets.length, 1);
    near(dets[0].x1, 300, 1e-3); near(dets[0].x2, 500, 1e-3);
    near(dets[0].y1, 250, 1e-3); near(dets[0].y2, 350, 1e-3);
    assert.equal(dets[0].cls, 2);
  });
}

test("decode clips boxes to the frame", () => {
  const lb = letterboxParams(W, H, 640);
  const { data, dims } = makeOutput([{ cx: 10, cy: 300, w: 100, h: 100, cls: 0, score: 0.9 }], 6, false);
  const [d] = decodeYolo(data, dims, lb, W, H, 0.3);
  assert.equal(d.x1, 0);
});

test("NMS removes the same bill detected as two classes (class-agnostic)", () => {
  const a = box(600, 360, 300, 150, 2, 0.9);
  const b = box(605, 362, 300, 150, 3, 0.7); // same place, different class
  const c = box(200, 360, 150, 100, 1, 0.8); // different bill
  const kept = nms([a, b, c], 0.45);
  assert.equal(kept.length, 2);
  assert.ok(kept.includes(a) && kept.includes(c));
});

test("iou of identical boxes is 1, disjoint is 0", () => {
  const a = box(100, 100, 50, 50, 0, 1);
  near(iou(a, a), 1, 1e-6);
  assert.equal(iou(a, box(500, 500, 50, 50, 0, 1)), 0);
});

// ---------- logic.js: analyze ----------
const i100 = labels.findIndex((l) => l.value === 100);
const i50 = labels.findIndex((l) => l.value === 50);
const i1000 = labels.findIndex((l) => l.value === 1000);

test("analyze: two clean bills -> ok and correct total", () => {
  const r = analyze([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9)], W, H, labels, CONFIG);
  assert.equal(r.state, "ok"); assert.equal(r.total, 150); assert.equal(r.accepted.length, 2);
});
test("analyze: nothing -> none", () => {
  assert.equal(analyze([], W, H, labels, CONFIG).state, "none");
});
test("analyze: bill touching frame edge -> edge", () => {
  assert.equal(analyze([box(100, 360, 400, 180, i100, 0.95)], W, H, labels, CONFIG).state, "edge");
});
test("analyze: overlapping bills -> overlap", () => {
  const r = analyze([box(500, 360, 400, 180, i100, 0.95), box(620, 380, 400, 180, i50, 0.9)], W, H, labels, CONFIG);
  assert.equal(r.state, "overlap");
});
test("analyze: low-confidence bill -> unsure, and it is NOT added to the total", () => {
  const r = analyze([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.45)], W, H, labels, CONFIG);
  assert.equal(r.state, "unsure"); assert.equal(r.total, 100);
});
test("analyze: tiny bill -> far", () => {
  assert.equal(analyze([box(640, 360, 60, 30, i100, 0.95)], W, H, labels, CONFIG).state, "far");
});
test("analyze: same bills give the same key regardless of order", () => {
  const a = analyze([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9)], W, H, labels, CONFIG);
  const b = analyze([box(350, 360, 400, 180, i50, 0.95), box(900, 360, 400, 180, i100, 0.9)], W, H, labels, CONFIG);
  assert.equal(a.key, b.key);
});

// ---------- logic.js: tracker ----------
const okResult = (dets) => analyze(dets, W, H, labels, CONFIG);
const twoBills = () => okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9)]);
const nothing = () => okResult([]);

test("tracker: announces after 3 stable frames, once only", () => {
  const t = new Tracker(CONFIG);
  assert.equal(t.update(twoBills(), 0), null);
  assert.equal(t.update(twoBills(), 150), null);
  const ev = t.update(twoBills(), 300);
  assert.equal(ev.type, "result"); assert.equal(ev.result.total, 150);
  for (let i = 0; i < 20; i++) assert.equal(t.update(twoBills(), 450 + i * 150), null);
});
test("tracker: a flickering result is not announced", () => {
  const t = new Tracker(CONFIG);
  const one = () => okResult([box(350, 360, 400, 180, i100, 0.95)]);
  const evs = [t.update(twoBills(), 0), t.update(one(), 150), t.update(twoBills(), 300), t.update(one(), 450)];
  assert.ok(evs.every((e) => e === null));
});
test("tracker: re-announces after the bills are removed and new ones shown", () => {
  const t = new Tracker(CONFIG);
  [0, 150, 300].forEach((x) => t.update(twoBills(), x));
  t.update(nothing(), 450); t.update(nothing(), 600);
  const thousand = () => okResult([box(640, 360, 400, 180, i1000, 0.95)]);
  t.update(thousand(), 750); t.update(thousand(), 900);
  const ev = t.update(thousand(), 1050);
  assert.equal(ev.type, "result"); assert.equal(ev.result.total, 1000);
});
test("tracker: guidance is rate-limited and does not interrupt a locked result", () => {
  const t = new Tracker(CONFIG);
  const edge = () => okResult([box(100, 360, 400, 180, i100, 0.95)]);
  assert.equal(t.update(edge(), 0).type, "guidance");
  assert.equal(t.update(edge(), 150), null);            // inside cooldown
  assert.equal(t.update(edge(), 3600).type, "guidance"); // after cooldown
  const t2 = new Tracker(CONFIG);
  [0, 150, 300].forEach((x) => t2.update(twoBills(), x));
  assert.equal(t2.update(edge(), 5000), null);          // result already announced
});
test("tracker: 'none' guidance only after a long idle period", () => {
  const t = new Tracker(CONFIG);
  assert.equal(t.update(nothing(), 0), null);
  assert.equal(t.update(nothing(), 3000), null);
  assert.equal(t.update(nothing(), 6100).state, "none");
  assert.equal(t.update(nothing(), 7000), null);
});
test("tracker.manual: answers immediately", () => {
  const t = new Tracker(CONFIG);
  assert.equal(t.manual(twoBills()).type, "result");
  assert.equal(t.manual(okResult([box(100, 360, 400, 180, i100, 0.95)])).state, "edge");
});

// ---------- spoken text ----------
test("resultText English", () => {
  const r = twoBills();
  assert.equal(resultText(r, labels, "en"), "Total 150 pesos. 1 bill of 100 pesos, 1 bill of 50 pesos.");
  const single = okResult([box(640, 360, 400, 180, i100, 0.95)]);
  assert.equal(resultText(single, labels, "en"), "100 pesos.");
});
test("resultText groups repeated bills and pluralizes", () => {
  const r = okResult([box(250, 360, 300, 150, i100, 0.95), box(640, 360, 300, 150, i100, 0.95), box(1030, 360, 300, 150, i50, 0.95)]);
  assert.equal(r.total, 250);
  assert.equal(resultText(r, labels, "en"), "Total 250 pesos. 2 bills of 100 pesos, 1 bill of 50 pesos.");
});
test("resultText Filipino", () => {
  const r = twoBills();
  assert.equal(resultText(r, labels, "fil"), "Kabuuan: 150 piso. 1 na 100 piso, 1 na 50 piso.");
});
test("every guidance state has text in both languages", () => {
  for (const lang of ["en", "fil"]) for (const s of ["none", "edge", "overlap", "unsure", "far", "dark", "bright"]) {
    assert.ok(guidanceText(s, lang).length > 5, `${lang}.${s}`);
  }
});
test("resultText merges classes with the same value (paper + polymer 1000)", () => {
  const L = [{ name: "1000_Pesos", value: 1000, type: "bill" }, { name: "Polymer_1000_Pesos", value: 1000, type: "bill" }];
  const r = analyze([box(250, 360, 300, 150, 0, 0.95), box(900, 360, 300, 150, 1, 0.95)], 1280, 720, L, CONFIG);
  assert.equal(r.total, 2000);
  assert.equal(resultText(r, L, "en"), "Total 2000 pesos. 2 bills of 1000 pesos.");
});

// ---------- lighting ----------
const flat = (size, v) => new Uint8ClampedArray(size * size * 4).fill(v);
const fullLb = (size) => ({ padX: 0, padY: 0, newW: size, newH: size, size });
test("lightStats: dark, normal and washed-out pictures", () => {
  assert.ok(lightStats(flat(16, 20), 16, fullLb(16), 1).mean < 25);
  near(lightStats(flat(16, 128), 16, fullLb(16), 1).mean, 128, 0.01);
  const w = lightStats(flat(16, 252), 16, fullLb(16), 1);
  assert.ok(w.mean > 250 && w.blown === 1);
});
test("lightStats ignores the grey letterbox bars", () => {
  const size = 16, rgba = flat(size, 114);               // grey bars everywhere
  const lb = { padX: 0, padY: 4, newW: 16, newH: 8, size };
  for (let y = 4; y < 12; y++) for (let x = 0; x < 16; x++) { const i = (y * size + x) * 4; rgba[i] = rgba[i + 1] = rgba[i + 2] = 10; }
  assert.ok(lightStats(rgba, size, lb, 1).mean < 15);    // only the dark picture area counts
});
test("classifyLight thresholds", () => {
  assert.equal(classifyLight({ mean: 20, blown: 0 }, CONFIG), "dark");
  assert.equal(classifyLight({ mean: 120, blown: 0 }, CONFIG), "ok");
  assert.equal(classifyLight({ mean: 230, blown: 0.1 }, CONFIG), "bright");
  assert.equal(classifyLight({ mean: 150, blown: 0.5 }, CONFIG), "bright");   // glare patch
  assert.equal(classifyLight(undefined, CONFIG), "ok");
});
test("LightMonitor needs several bad frames in a row", () => {
  const m = new LightMonitor(CONFIG);
  for (let i = 0; i < CONFIG.lightFrames - 1; i++) assert.equal(m.push("dark"), "ok");
  assert.equal(m.push("dark"), "dark");
  assert.equal(m.push("ok"), "ok");
  assert.equal(m.push("dark"), "ok");   // flicker resets
});
test("analyze: bad light explains an empty or unsure picture, but never overrides a clear result", () => {
  assert.equal(analyze([], W, H, labels, CONFIG, "dark").state, "dark");
  assert.equal(analyze([], W, H, labels, CONFIG, "ok").state, "none");
  assert.equal(analyze([box(640, 360, 400, 180, i100, 0.45)], W, H, labels, CONFIG, "bright").state, "bright");
  assert.equal(analyze([box(640, 360, 400, 180, i100, 0.95)], W, H, labels, CONFIG, "dark").state, "ok");
});
test("Tracker: speaks lighting guidance once, then waits for the cooldown", () => {
  const t = new Tracker(CONFIG);
  const dark = () => analyze([], W, H, labels, CONFIG, "dark");
  const first = t.update(dark(), 0);
  assert.deepEqual(first, { type: "guidance", state: "dark" });
  for (let i = 1; i < 30; i++) assert.equal(t.update(dark(), i * 150), null);   // 4.5 s: still quiet
  assert.equal(t.update(dark(), CONFIG.lightCooldownMs + 10).state, "dark");   // speaks again after the cooldown
});
test("Tracker: a bill removed in the dark still resets the 'already announced' lock", () => {
  const t = new Tracker(CONFIG);
  for (let i = 0; i < 3; i++) t.update(twoBills(), i * 150);          // announced and locked
  t.update(analyze([], W, H, labels, CONFIG, "dark"), 1000);
  t.update(analyze([], W, H, labels, CONFIG, "dark"), 1150);
  let ev = null;
  for (let i = 0; i < 3; i++) ev = t.update(twoBills(), 2000 + i * 150) || ev;
  assert.equal(ev && ev.type, "result");                              // same bills announced again
});

console.log(`\n${passed} tests passed`);
