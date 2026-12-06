// Run with: node tests/test.mjs
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { CONFIG } from "../config.js";
import { letterboxParams, decodeYolo, nms, iou, lightStats, parseModelNames } from "../detect.js";
import { classify, attachGestures, GESTURE } from "../gestures.js";
import { amountClips, resultClips, guidanceClips, tallyClips, allClipNames } from "../audio.js";
import { analyze, Tracker, resultText, guidanceText, classifyLight, LightMonitor, reconcileLabels, STRINGS } from "../logic.js";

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
  assert.equal(analyze([box(100, 360, 400, 180, i100, 0.85)], W, H, labels, CONFIG).state, "edge");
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
// timing off, so these tests count frames only
const TC = { ...CONFIG, stableMs: 0, unlockMs: 0, graceFrames: 0, fastScore: 2, edgeConfidence: 2 };
const STRICT = { ...CONFIG, edgeConfidence: 2 };   // the old rule: any bill touching the edge is cut off
const okResult = (dets) => analyze(dets, W, H, labels, STRICT);
const twoBills = () => okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9)]);
const nothing = () => okResult([]);

test("tracker: announces after 3 stable frames, once only", () => {
  const t = new Tracker(TC);
  assert.equal(t.update(twoBills(), 0), null);
  assert.equal(t.update(twoBills(), 150), null);
  const ev = t.update(twoBills(), 300);
  assert.equal(ev.type, "result"); assert.equal(ev.result.total, 150);
  for (let i = 0; i < 20; i++) assert.equal(t.update(twoBills(), 450 + i * 150), null);
});
test("tracker: a flickering result is not announced", () => {
  const t = new Tracker(TC);
  const one = () => okResult([box(350, 360, 400, 180, i100, 0.95)]);
  const evs = [t.update(twoBills(), 0), t.update(one(), 150), t.update(twoBills(), 300), t.update(one(), 450)];
  assert.ok(evs.every((e) => e === null));
});
test("tracker: re-announces after the bills are removed and new ones shown", () => {
  const t = new Tracker(TC);
  [0, 150, 300].forEach((x) => t.update(twoBills(), x));
  t.update(nothing(), 450); t.update(nothing(), 600);
  const thousand = () => okResult([box(640, 360, 400, 180, i1000, 0.95)]);
  t.update(thousand(), 750); t.update(thousand(), 900);
  const ev = t.update(thousand(), 1050);
  assert.equal(ev.type, "result"); assert.equal(ev.result.total, 1000);
});
test("tracker: guidance is rate-limited and does not interrupt a locked result", () => {
  const t = new Tracker(TC);
  const edge = () => okResult([box(100, 360, 400, 180, i100, 0.95)]);
  assert.equal(t.update(edge(), 0).type, "guidance");
  assert.equal(t.update(edge(), 150), null);            // inside cooldown
  assert.equal(t.update(edge(), 3600).type, "guidance"); // after cooldown
  const t2 = new Tracker(TC);
  [0, 150, 300].forEach((x) => t2.update(twoBills(), x));
  assert.equal(t2.update(edge(), 5000), null);          // result already announced
});
test("tracker: 'none' guidance only after a long idle period", () => {
  const t = new Tracker(TC);
  assert.equal(t.update(nothing(), 0), null);
  assert.equal(t.update(nothing(), 3000), null);
  assert.equal(t.update(nothing(), 6100).state, "none");
  assert.equal(t.update(nothing(), 7000), null);
});
test("tracker.manual: answers immediately", () => {
  const t = new Tracker(TC);
  assert.equal(t.manual(twoBills()).type, "result");
  assert.equal(t.manual(okResult([box(100, 360, 400, 180, i100, 0.95)])).state, "edge");
});

test("tracker: also needs the result to stay steady for stableMs", () => {
  const t = new Tracker({ ...TC, stableMs: 1500 });
  assert.equal(t.update(twoBills(), 0), null);
  assert.equal(t.update(twoBills(), 150), null);
  assert.equal(t.update(twoBills(), 300), null);       // 3 frames, but only 0.3 s
  assert.equal(t.update(twoBills(), 1400), null);
  assert.equal(t.update(twoBills(), 1500).type, "result");
});
test("tracker: a clear result is not announced if it flickers away before stableMs", () => {
  const t = new Tracker({ ...TC, stableMs: 1500 });
  const edge = () => okResult([box(100, 360, 400, 180, i100, 0.95)]);
  [0, 150, 300].forEach((x) => t.update(twoBills(), x));
  t.update(edge(), 1000);                              // breaks the run
  assert.equal(t.update(twoBills(), 1500), null);
  assert.equal(t.update(twoBills(), 2000), null);
  assert.equal(t.update(twoBills(), 3000).type, "result");
});
test("tracker: an unclear picture for unlockMs releases the lock so the same value is announced again", () => {
  const t = new Tracker({ ...TC, unlockMs: 2500 });
  const edge = () => okResult([box(100, 360, 400, 180, i100, 0.95)]);
  [0, 150, 300].forEach((x) => t.update(twoBills(), x));      // announced and locked
  t.update(edge(), 1000); t.update(edge(), 2000);
  assert.equal(t.update(twoBills(), 2100), null);             // too soon: still locked, back to the same bills
  t.update(edge(), 3000); t.update(edge(), 6000);             // unclear for over 2.5 s: unlocked
  [6100, 6250].forEach((x) => t.update(twoBills(), x));
  assert.equal(t.update(twoBills(), 6400).type, "result");
});

// ---------- cut-off bills and noise ----------
test("a faint random object at the edge does not block the bills in front", () => {
  const r = okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9), box(20, 360, 120, 100, i1000, 0.35)]);
  assert.equal(r.state, "ok"); assert.equal(r.total, 150); assert.equal(r.partial, 0);
});
test("a tiny faint detection is ignored, a bill-sized faint one still makes it 'unsure'", () => {
  assert.equal(okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 300, 30, 20, i50, 0.55)]).state, "ok");
  assert.equal(okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.55)]).state, "unsure");
});
test("a confident cut-off bill does not hide the complete ones: 'at least' plus a warning", () => {
  const r = okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9), box(1240, 360, 200, 180, i1000, 0.92)]);
  assert.equal(r.state, "ok"); assert.equal(r.total, 150); assert.equal(r.partial, 1);
  assert.match(resultText(r, labels, "en"), /^At least 150 pesos\. .*Another bill is cut off\. Move the bill to the left\.$/);
  assert.match(resultText(r, labels, "fil"), /^Hindi bababa sa 150 piso\./);
  assert.notEqual(r.key, twoBills().key);                       // a changed picture is announced again
});
test("a single complete bill plus a cut-off one", () => {
  const r = okResult([box(350, 360, 400, 180, i100, 0.95), box(1240, 360, 200, 180, i1000, 0.92)]);
  assert.equal(resultText(r, labels, "en"), "At least 100 pesos. Another bill is cut off. Move the bill to the left.");
});
test("only a cut-off bill in view still says 'edge'; overlap still blocks", () => {
  assert.equal(okResult([box(1240, 360, 200, 180, i1000, 0.92)]).state, "edge");
  assert.equal(okResult([box(350, 360, 400, 180, i100, 0.95), box(420, 360, 400, 180, i50, 0.9)]).state, "overlap");
});

// ---------- less hassle: confident edge bills, shaky hands, fast path ----------
test("a bill touching the edge counts when the model is very sure, and is 'cut off' when it is only fairly sure", () => {
  const sure = analyze([box(1240, 360, 200, 180, i1000, 0.95)], W, H, labels, CONFIG);
  assert.equal(sure.state, "ok"); assert.equal(sure.total, 1000); assert.equal(sure.partial, 0);
  const fair = analyze([box(1240, 360, 200, 180, i1000, 0.85)], W, H, labels, CONFIG);
  assert.equal(fair.state, "edge"); assert.equal(fair.partial, 1);
});
test("tracker: one or two shaky frames do not restart the hold", () => {
  const t = new Tracker({ ...TC, graceFrames: 2 });
  const edge = () => okResult([box(100, 360, 400, 180, i100, 0.95)]);
  assert.equal(t.update(twoBills(), 0), null);
  assert.equal(t.update(twoBills(), 100), null);
  assert.equal(t.update(edge(), 200), null);        // shaky frame, forgiven
  assert.equal(t.update(nothing(), 300), null);     // dropout, forgiven
  assert.equal(t.update(twoBills(), 400).type, "result");
  const strict = new Tracker({ ...TC, graceFrames: 0 });   // without forgiveness the same sequence needs a fresh start
  [0, 100].forEach((x) => strict.update(twoBills(), x)); strict.update(edge(), 200); strict.update(nothing(), 300);
  assert.equal(strict.update(twoBills(), 400), null);
});
test("tracker: three bad frames in a row do restart the hold, and a changed picture is not announced early", () => {
  const t = new Tracker({ ...TC, graceFrames: 2 });
  const edge = () => okResult([box(100, 360, 400, 180, i100, 0.95)]);
  [0, 100].forEach((x) => t.update(twoBills(), x));
  [200, 300, 400].forEach((x) => t.update(edge(), x));
  assert.equal(t.update(twoBills(), 500), null);
  const one = () => okResult([box(640, 360, 400, 180, i100, 0.95)]);
  const u = new Tracker({ ...TC, graceFrames: 2 });
  [0, 100].forEach((x) => u.update(twoBills(), x));
  assert.equal(u.update(one(), 200), null);          // a one-off different reading is ignored...
  assert.equal(u.update(twoBills(), 300).type, "result");
});
test("tracker: very confident bills are announced after the short hold", () => {
  const t = new Tracker({ ...TC, stableMs: 1500, fastScore: 0.92, fastFrames: 2, fastMs: 700 });
  assert.equal(t.update(twoBills(), 0), null);        // scores 0.95 and 0.9: the lower one is under fastScore
  const sure = () => okResult([box(350, 360, 400, 180, i100, 0.96), box(900, 360, 400, 180, i50, 0.95)]);
  const f = new Tracker({ ...TC, stableMs: 1500, fastScore: 0.92, fastFrames: 2, fastMs: 700 });
  assert.equal(f.update(sure(), 0), null);
  assert.equal(f.update(sure(), 400), null);
  assert.equal(f.update(sure(), 750).type, "result");  // 0.75 s, no need to wait 1.5 s
});

// ---------- which way to move ----------
const ana = (dets) => analyze(dets, W, H, labels, CONFIG);
test("edgeMoves: a bill cut off at an edge must move the OTHER way", () => {
  assert.deepEqual(ana([box(100, 360, 400, 180, i100, 0.85)]).dirs, ["right"]);          // cut at the left edge
  assert.deepEqual(ana([box(1200, 360, 400, 180, i100, 0.85)]).dirs, ["left"]);          // cut at the right edge
  assert.deepEqual(ana([box(640, 60, 400, 180, i100, 0.85)]).dirs, ["down"]);            // cut at the top
  assert.deepEqual(ana([box(640, 680, 400, 180, i100, 0.85)]).dirs, ["up"]);             // cut at the bottom
  assert.deepEqual(ana([box(100, 60, 400, 180, i100, 0.85)]).dirs, ["right", "down"]);   // top-left corner
});
test("edgeMoves: a bill that is too big for the picture gets the general message, no direction", () => {
  const r = ana([box(640, 360, 1400, 180, i100, 0.85)]);
  assert.equal(r.state, "edge"); assert.deepEqual(r.dirs, []);
});
test("an unsure detection touching the edge gives directions instead of 'unsure'", () => {
  const r = ana([box(100, 360, 400, 180, i100, 0.55)]);
  assert.equal(r.state, "edge"); assert.deepEqual(r.dirs, ["right"]);
  assert.equal(ana([box(640, 360, 400, 180, i100, 0.55)]).state, "unsure");   // not at the edge: still 'unsure'
});
test("guidanceText and guidanceClips say which way, in both languages", () => {
  assert.equal(guidanceText("edge", "en", ["right"]), "Move the bill to the right.");
  assert.equal(guidanceText("edge", "en", ["right", "down"]), "Move the bill to the right and down.");
  assert.equal(guidanceText("edge", "fil", ["left", "up"]), "Ilipat ang pera pakaliwa at pataas.");
  assert.equal(guidanceText("edge", "en", []), STRINGS.en.edge);
  assert.equal(guidanceText("far", "en", ["right"]), STRINGS.en.far);
  assert.deepEqual(guidanceClips("edge", ["right", "down"]), ["move-bill", "dir-right", "and", "dir-down"]);
  assert.deepEqual(guidanceClips("edge", []), ["guide-edge"]);
  for (const lang of ["en", "fil"]) {
    const all = new Set(allClipNames(lang));
    for (const n of guidanceClips("edge", ["left", "up"])) assert.ok(all.has(n), n);
  }
});
test("a cut-off bill too big for the picture keeps the general 'move farther away' note", () => {
  const r = ana([box(350, 300, 400, 180, i100, 0.95), box(640, 650, 1400, 120, i1000, 0.85)]);
  assert.equal(r.state, "ok"); assert.equal(r.partial, 1); assert.deepEqual(r.dirs, []);
  assert.match(resultText(r, labels, "en"), /Move the phone farther away\.$/);
  assert.equal(resultClips(r, labels, "fil").at(-1), "cutnote");
});
test("tracker: the direction reaches the guidance event and repeats faster than other guidance", () => {
  const t = new Tracker({ ...TC, guidanceCooldownMs: 3500, dirCooldownMs: 2500 });
  const left = () => ana([box(100, 360, 400, 180, i100, 0.85)]);
  const e1 = t.update(left(), 10000);
  assert.equal(e1.type, "guidance"); assert.deepEqual(e1.dirs, ["right"]);
  assert.equal(t.update(left(), 11500), null);
  assert.equal(t.update(left(), 12600).type, "guidance");      // 2.6 s later: allowed (3.5 s would not be)
});

// ---------- recorded clips ----------
test("amountClips spells every total with one clip per place", () => {
  assert.deepEqual(amountClips(20), ["amount-20"]);
  assert.deepEqual(amountClips(150), ["amount-100", "amount-50"]);
  assert.deepEqual(amountClips(1550), ["amount-1000", "amount-500", "amount-50"]);
  assert.deepEqual(amountClips(70), ["amount-70"]);
  assert.deepEqual(amountClips(2300), ["amount-2000", "amount-300"]);
  for (const bad of [0, 15, 10000, -20, 12.5, NaN]) assert.equal(amountClips(bad), null);
});
test("every reachable total can be spelled, and only with names that allClipNames lists", () => {
  const all = new Set(allClipNames());
  for (let t = 10; t <= 9990; t += 10) for (const n of amountClips(t)) assert.ok(all.has(n), n);
});
test("resultClips: single bill, several bills, merged values, cut-off note", () => {
  assert.deepEqual(resultClips(okResult([box(640, 360, 400, 180, i100, 0.95)]), labels), ["amount-100", "pesos"]);
  const two = resultClips(twoBills(), labels);
  assert.deepEqual(two.slice(0, 5), ["kabuuan", "amount-100", "amount-50", "pesos", "count-1"]);
  assert.equal(two.join(" "), "kabuuan amount-100 amount-50 pesos count-1 na amount-100 pesos na bill count-1 na amount-50 pesos na bill");
  const cut = okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9), box(1240, 360, 200, 180, i1000, 0.92)]);
  const c = resultClips(cut, labels);
  assert.equal(c[0], "atleast"); assert.deepEqual(c.slice(-3), ["cutnote-short", "move-bill", "dir-left"]);
  assert.deepEqual(resultClips(okResult([box(350, 360, 400, 180, i100, 0.95), box(1240, 360, 200, 180, i1000, 0.92)]), labels), ["atleast", "amount-100", "pesos", "cutnote-short", "move-bill", "dir-left"]);
  assert.deepEqual(guidanceClips("edge"), ["guide-edge"]);
});
test("resultClips in English: total, 'bill of' / 'bills of', cut-off note", () => {
  const en = resultClips(twoBills(), labels, "en");
  assert.equal(en.join(" "), "total amount-100 amount-50 pesos count-1 bill of amount-100 pesos count-1 bill of amount-50 pesos");
  const two100 = okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i100, 0.9)]);
  assert.equal(resultClips(two100, labels, "en").join(" "), "total amount-200 pesos count-2 bills of amount-100 pesos");
  const cut = okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i50, 0.9), box(1240, 360, 200, 180, i1000, 0.92)]);
  assert.equal(resultClips(cut, labels, "en")[0], "atleast");
  assert.deepEqual(resultClips(cut, labels, "en").slice(-3), ["cutnote-short", "move-bill", "dir-left"]);
});
test("every clip a result or guidance can ask for is in allClipNames of that language", () => {
  for (const lang of ["fil", "en"]) {
    const all = new Set(allClipNames(lang));
    const results = [twoBills(), okResult([box(640, 360, 400, 180, i100, 0.95)]), okResult([box(350, 360, 400, 180, i100, 0.95), box(900, 360, 400, 180, i100, 0.9), box(1240, 360, 200, 180, i1000, 0.92)])];
    for (const r of results) for (const n of resultClips(r, labels, lang)) assert.ok(all.has(n), `${lang}: ${n}`);
    for (const s of ["none", "edge", "overlap", "unsure", "far", "dark", "bright"]) assert.ok(all.has(guidanceClips(s)[0]));
  }
  assert.ok(allClipNames("en").includes("bills") && !allClipNames("fil").includes("bills"));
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
  const t = new Tracker(TC);
  const dark = () => analyze([], W, H, labels, CONFIG, "dark");
  const first = t.update(dark(), 0);
  assert.deepEqual(first, { type: "guidance", state: "dark" });
  for (let i = 1; i < 30; i++) assert.equal(t.update(dark(), i * 150), null);   // 4.5 s: still quiet
  assert.equal(t.update(dark(), CONFIG.lightCooldownMs + 10).state, "dark");   // speaks again after the cooldown
});
test("Tracker: a bill removed in the dark still resets the 'already announced' lock", () => {
  const t = new Tracker(TC);
  for (let i = 0; i < 3; i++) t.update(twoBills(), i * 150);          // announced and locked
  t.update(analyze([], W, H, labels, CONFIG, "dark"), 1000);
  t.update(analyze([], W, H, labels, CONFIG, "dark"), 1150);
  let ev = null;
  for (let i = 0; i < 3; i++) ev = t.update(twoBills(), 2000 + i * 150) || ev;
  assert.equal(ev && ev.type, "result");                              // same bills announced again
});


const fakeModel = (txt) => { const b = new Uint8Array(70000); b.set(new TextEncoder().encode(txt), 69000); return b; };
test("parseModelNames reads Ultralytics metadata from the end of a model file", () => {
  const names = parseModelNames(fakeModel("\n\x05names\x42{0: '1000_Pesos', 1: '100_Pesos', 2: '20_Pesos'}\x12\x05stride"));
  assert.deepEqual(names, ["1000_Pesos", "100_Pesos", "20_Pesos"]);
  assert.equal(parseModelNames(new Uint8Array(1000)), null);
});
test("reconcileLabels keeps matching labels and rebuilds stale ones from the model", () => {
  const model = ["1000_Pesos", "100_Pesos", "200_Pesos", "20_Pesos", "500_Pesos", "50_Pesos"];
  const stale = [20, 50, 100, 200, 500, 1000].map((v) => ({ name: "php" + v, value: v, type: "bill" }));
  const r = reconcileLabels(stale, model);
  assert.equal(r.changed, true);
  assert.deepEqual(r.labels.map((c) => c.value), [1000, 100, 200, 20, 500, 50]);
  const ok = reconcileLabels(r.labels, model);
  assert.equal(ok.changed, false);
  assert.equal(reconcileLabels(stale, null).changed, false);
  assert.equal(reconcileLabels(stale, ["a", "b"]).changed, false);
});

// ---------- one-at-a-time counting ----------
const OC = { ...TC, oneAtATime: true, tallyGapMs: 1000 };
const oneBill = (cls = i100, score = 0.95) => okResult([box(640, 360, 400, 180, cls, score)]);
const feed = (t, r, from, n, step = 100) => { let ev = null; for (let i = 0; i < n; i++) ev = t.update(r, from + i * step) || ev; return ev; };

test("one-at-a-time: counts a bill once, even if a different bill appears without an empty scene in between", () => {
  const t = new Tracker(OC);
  const first = feed(t, oneBill(i100), 0, 4);
  assert.equal(first.type, "result");
  assert.equal(first.result.total, 100);
  // someone swaps in a 50 without taking the first away: nothing is counted
  assert.equal(feed(t, oneBill(i50), 1000, 6), null);
  assert.equal(t.manual(oneBill(i50)).type, "already");
});
test("one-at-a-time: the next bill counts after the scene has been empty long enough", () => {
  const t = new Tracker(OC);
  feed(t, oneBill(i100), 0, 4);
  feed(t, nothing(), 500, 5, 100);                      // empty for only 0.4 s
  assert.equal(feed(t, oneBill(i100), 1000, 5), null);  // still waiting: it was a flicker, not a new bill
  feed(t, nothing(), 2000, 15, 100);                    // empty for 1.4 s
  const second = feed(t, oneBill(i50), 4000, 4);
  assert.equal(second.type, "result");
  assert.equal(second.result.total, 50);
});
test("one-at-a-time: a cut-off bill is not counted, the user is told which way to move it", () => {
  const t = new Tracker(OC);
  const cut = analyze([box(1180, 360, 400, 180, i100, 0.7), box(640, 360, 300, 150, i50, 0.95)], W, H, labels, CONFIG);
  assert.ok(cut.partial > 0 || cut.state !== "ok");
  const ev = feed(t, { ...oneBill(i100), partial: 1, dirs: ["left"], key: "x|cut" }, 0, 6, 1000);
  assert.equal(ev.type, "guidance");
  assert.equal(ev.state, "edge");
  assert.deepEqual(ev.dirs, ["left"]);
  assert.equal(t.waitEmpty, false);   // nothing was counted, so the next frame can still count
});
test("one-at-a-time: Scan now counts one bill immediately, and not twice", () => {
  const t = new Tracker(OC);
  assert.equal(t.manual(oneBill(i100)).type, "result");
  assert.equal(t.manual(oneBill(i100)).type, "already");
});
test("all-at-once mode is unchanged (no waiting for an empty scene)", () => {
  const t = new Tracker(TC);
  feed(t, oneBill(i100), 0, 4);
  assert.equal(feed(t, oneBill(i50), 1000, 4).type, "result");
});
test("tallyClips: first bill alone, later bills with the running total, fil and en", () => {
  assert.deepEqual(tallyClips(100, 100, "fil"), ["amount-100", "pesos"]);
  assert.deepEqual(tallyClips(50, 150, "fil"), ["amount-50", "pesos", "kabuuan", "amount-100", "amount-50", "pesos"]);
  assert.deepEqual(tallyClips(50, 150, "en"), ["amount-50", "pesos", "total", "amount-100", "amount-50", "pesos"]);
  assert.deepEqual(tallyClips(null, 150, "en"), ["total", "amount-100", "amount-50", "pesos"]);
  assert.equal(tallyClips(100, 12000, "en"), null);   // too big for the recorded clips: the phone voice reads it
});
test("tally clip names are part of the offline set in both languages", () => {
  for (const lang of ["fil", "en"]) for (const n of ["mode-one", "mode-all", "tally-cleared", "tally-undone"]) assert.ok(allClipNames(lang).includes(n), n);
  assert.ok(STRINGS.en.tallyCleared && STRINGS.fil.tallyUndone && STRINGS.fil.modeOne && STRINGS.en.modeAll);
});

// ---------- gestures ----------
test("gestures: tap, hold, and the four swipes are told apart", () => {
  assert.equal(classify({ dx: 3, dy: -4, dt: 120 }), "tap");
  assert.equal(classify({ dx: 0, dy: 0, dt: 900 }), "hold");
  assert.equal(classify({ dx: 140, dy: 20, dt: 200 }), "right");
  assert.equal(classify({ dx: -140, dy: -30, dt: 200 }), "left");
  assert.equal(classify({ dx: 10, dy: -150, dt: 250 }), "up");
  assert.equal(classify({ dx: -10, dy: 150, dt: 250 }), "down");
});
test("gestures: slow drags, short drags and diagonals do nothing", () => {
  assert.equal(classify({ dx: 140, dy: 0, dt: 1500 }), null);   // too slow
  assert.equal(classify({ dx: 40, dy: 0, dt: 200 }), null);     // too short, too far for a tap
  assert.equal(classify({ dx: 100, dy: 90, dt: 200 }), null);   // diagonal
});
const fakeTarget = () => {
  const h = {};
  return { addEventListener: (n, f) => { h[n] = f; }, setPointerCapture() {}, fire: (n, e = {}) => h[n] && h[n](e) };
};
const touch = (t, id, x, y) => t.fire("pointerdown", { pointerId: id, clientX: x, clientY: y });
const lift = (t, id, x, y) => t.fire("pointerup", { pointerId: id, clientX: x, clientY: y });
const rig = (g = { ...GESTURE, holdMs: 30 }) => {
  const t = fakeTarget(), calls = [];
  attachGestures(t, Object.fromEntries(["tap", "hold", "left", "right", "up", "down"].map((k) => [k, () => calls.push(k)])), g);
  return { t, calls };
};
test("gestures: a tap fires once, and its own click does not fire a second time", () => {
  const { t, calls } = rig();
  touch(t, 1, 100, 100); lift(t, 1, 102, 101);
  t.fire("click");                                   // the click that follows a real tap
  assert.deepEqual(calls, ["tap"]);
});
test("gestures: a click with no touch before it (screen reader, keyboard) counts as a tap", async () => {
  const { t, calls } = rig();
  await new Promise((r) => setTimeout(r, 20));
  t.fire("click");
  assert.deepEqual(calls, ["tap"]);
});
test("gestures: holding fires hold while the finger is down, and lifting does nothing more", async () => {
  const { t, calls } = rig();
  touch(t, 1, 100, 100);
  await new Promise((r) => setTimeout(r, 60));
  assert.deepEqual(calls, ["hold"]);
  lift(t, 1, 100, 100);
  assert.deepEqual(calls, ["hold"]);
});
test("gestures: swiping cancels the hold, and a swipe fires its direction only", async () => {
  const { t, calls } = rig();
  touch(t, 1, 100, 300);
  t.fire("pointermove", { pointerId: 1, clientX: 100, clientY: 220 });
  await new Promise((r) => setTimeout(r, 60));
  lift(t, 1, 100, 180);
  assert.deepEqual(calls, ["up"]);
});
test("gestures: a second finger cancels everything", () => {
  const { t, calls } = rig();
  touch(t, 1, 100, 100); touch(t, 2, 200, 200);
  lift(t, 2, 200, 200); lift(t, 1, 100, 100);
  assert.deepEqual(calls, []);
});
test("tally restore clip and welcome text mention the gestures", () => {
  assert.ok(allClipNames("en").includes("tally-restored") && allClipNames("fil").includes("tally-restored"));
  assert.match(STRINGS.en.welcome, /tap anywhere/i);
  assert.match(STRINGS.fil.welcome, /kahit saan/i);
});
test("audio folders are named like config.audioLangs (a folder called 'eng' is never loaded)", () => {
  const folders = readdirSync(new URL("../audio/", import.meta.url));
  assert.deepEqual(folders.filter((f) => !CONFIG.audioLangs.includes(f)), []);
});
console.log(`\n${passed} tests passed`);
