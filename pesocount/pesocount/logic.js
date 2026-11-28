// Framing guidance, result stability and spoken messages.
// Pure functions (no DOM) so they can be unit tested in Node.

import { iou } from "./detect.js";

/** Decide what the current frame means. `labels` is the classes array from labels.json. */
export function analyze(dets, frameW, frameH, labels, cfg, light = "ok") {
  const accepted = dets.filter((d) => d.score >= cfg.confThreshold);
  const uncertain = dets.filter((d) => d.score < cfg.confThreshold);

  const counts = {};
  let total = 0;
  for (const d of accepted) {
    counts[d.cls] = (counts[d.cls] || 0) + 1;
    total += labels[d.cls].value;
  }
  const key = Object.keys(counts).sort().map((c) => `${c}x${counts[c]}`).join(",");

  const badLight = light === "dark" || light === "bright";
  const base = { accepted, uncertain, counts, total, key, empty: dets.length === 0 };
  // Bad lighting explains an empty or unsure picture, so say that instead of "no money"
  if (dets.length === 0) return { ...base, state: badLight ? light : "none" };

  // Bill cut off by the frame edge
  const mx = frameW * cfg.edgeMargin, my = frameH * cfg.edgeMargin;
  const cutOff = dets.some((d) => d.x1 <= mx || d.y1 <= my || d.x2 >= frameW - mx || d.y2 >= frameH - my);
  if (cutOff) return { ...base, state: "edge" };

  // Bills lying on top of each other (overlap area relative to the smaller box)
  for (let i = 0; i < dets.length; i++) {
    for (let j = i + 1; j < dets.length; j++) {
      if (overlapRatio(dets[i], dets[j]) > cfg.overlapRatio) return { ...base, state: "overlap" };
    }
  }

  if (uncertain.length > 0) return { ...base, state: badLight ? light : "unsure" };

  // Too far away: smallest bill is a tiny part of the frame
  const frameArea = frameW * frameH;
  const smallest = Math.min(...dets.map((d) => (d.x2 - d.x1) * (d.y2 - d.y1)));
  if (smallest / frameArea < cfg.minAreaRatio) return { ...base, state: "far" };

  return { ...base, state: "ok" };
}

/** Turn brightness stats into "dark", "bright" or "ok". */
export function classifyLight(stats, cfg) {
  if (!stats) return "ok";
  if (stats.mean < cfg.darkMean) return "dark";
  if (stats.mean > cfg.brightMean || stats.blown > cfg.blownFraction) return "bright";
  return "ok";
}

/** Only reports bad lighting after it has been bad for several frames in a row (no flicker). */
export class LightMonitor {
  constructor(cfg) { this.n = cfg.lightFrames; this.hist = []; }
  push(cls) {
    this.hist.push(cls);
    if (this.hist.length > this.n) this.hist.shift();
    const same = this.hist.length === this.n && this.hist.every((c) => c === cls);
    return same && cls !== "ok" ? cls : "ok";
  }
  reset() { this.hist = []; }
}

export function overlapRatio(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (Math.min(areaA, areaB) + 1e-9);
}

/**
 * Decides when to speak. Feed it one analysis per frame.
 * Returns null, { type: "result", result } or { type: "guidance", state }.
 */
export class Tracker {
  constructor(cfg) {
    this.cfg = cfg;
    this.reset();
  }

  reset() {
    this.lastKey = null;
    this.run = 0;
    this.emptyRun = 0;
    this.lockedKey = null; // key already announced and still in view
    this.lastGuidanceAt = -Infinity;
    this.noneSince = null;
    this.lastNoneSpokenAt = -Infinity;
  }

  update(result, now) {
    const cfg = this.cfg;

    if (result.state === "none" || result.empty) {
      this.emptyRun++;
      this.run = 0;
      this.lastKey = null;
      if (this.noneSince === null) this.noneSince = now;
      if (this.emptyRun >= cfg.emptyFramesToReset) this.lockedKey = null; // ready for next scene
      if (result.state !== "none") {
        // empty picture caused by bad lighting: tell the user, but not too often
        if (now - this.lastGuidanceAt >= (cfg.lightCooldownMs || cfg.guidanceCooldownMs)) {
          this.lastGuidanceAt = now;
          return { type: "guidance", state: result.state };
        }
        return null;
      }
      // Speak "nothing detected" only after a long idle stretch, so it doesn't nag
      if (now - this.noneSince >= 6000 && now - this.lastNoneSpokenAt >= 12000) {
        this.lastNoneSpokenAt = now;
        return { type: "guidance", state: "none" };
      }
      return null;
    }

    this.emptyRun = 0;
    this.noneSince = null;

    if (result.state === "ok") {
      if (result.key === this.lastKey) this.run++;
      else { this.lastKey = result.key; this.run = 1; }
      if (this.run >= cfg.stableFrames && result.key !== this.lockedKey) {
        this.lockedKey = result.key;
        return { type: "result", result };
      }
      return null;
    }

    // Problem state (edge, overlap, unsure, far)
    this.run = 0;
    this.lastKey = null;
    if (this.lockedKey !== null) return null; // user is reading a result; don't interrupt
    const isLight = result.state === "dark" || result.state === "bright";
    const gap = isLight ? (cfg.lightCooldownMs || cfg.guidanceCooldownMs) : cfg.guidanceCooldownMs;
    if (now - this.lastGuidanceAt >= gap) {
      this.lastGuidanceAt = now;
      return { type: "guidance", state: result.state };
    }
    return null;
  }

  /** Scan button: always answers immediately from the current frame. */
  manual(result) {
    if (result.state === "ok") {
      this.lockedKey = result.key;
      return { type: "result", result };
    }
    return { type: "guidance", state: result.state };
  }
}

export const STRINGS = {
  en: {
    speechLang: ["en-PH", "en-US", "en"],
    none: "No money detected. Hold the bills in front of the camera.",
    edge: "Part of a bill is cut off. Move the phone farther away.",
    overlap: "Bills are overlapping. Spread them apart on a flat surface.",
    unsure: "I am not sure about one of the bills. Please try again.",
    far: "Move the phone closer.",
    dark: "It is too dark. Turn on the light or move somewhere brighter.",
    bright: "It is too bright, or there is glare. Move away from direct light or tilt the phone.",
    welcome: "PesoCount is ready. Lay your bills flat, point the camera at them, and hold still. I will say the total. Press the big button to scan right away.",
    cameraError: "I could not open the camera. Please allow camera access and reload.",
    noModel: "Demo mode. The detection model was not found, so results are simulated.",
    noBill: "No money detected.",
    torchOn: "Light on.",
    torchOff: "Light off.",
    total: (t) => `Total ${t} pesos.`,
    single: (v) => `${v} pesos.`,
    part: (n, v, type) => `${n} ${type}${n > 1 ? "s" : ""} of ${v} pesos`,
    billWord: "bill",
    coinWord: "coin",
  },
  fil: {
    speechLang: ["fil-PH", "tl-PH", "en-PH", "en-US"],
    none: "Walang nakitang pera. Itapat ang pera sa camera.",
    edge: "May putol na bahagi ng pera. Ilayo nang kaunti ang telepono.",
    overlap: "Magkapatong ang mga pera. Ihiwalay ang mga ito sa patag na ibabaw.",
    unsure: "Hindi ako sigurado sa isa sa mga pera. Subukan ulit.",
    far: "Ilapit ang telepono.",
    dark: "Masyadong madilim. Buksan ang ilaw o lumipat sa mas maliwanag na lugar.",
    bright: "Masyadong maliwanag o may silaw. Lumayo sa direktang ilaw o ikiling ang telepono.",
    welcome: "Handa na ang PesoCount. Ilatag nang patag ang pera, itutok ang camera, at huwag gumalaw. Sasabihin ko ang kabuuan. Pindutin ang malaking button para mag-scan agad.",
    cameraError: "Hindi ko mabuksan ang camera. Payagan ang camera at i-reload.",
    noModel: "Demo mode. Hindi nahanap ang model, kaya gawa-gawa lang ang resulta.",
    noBill: "Walang nakitang pera.",
    torchOn: "Bukas ang ilaw.",
    torchOff: "Patay ang ilaw.",
    total: (t) => `Kabuuan: ${t} piso.`,
    single: (v) => `${v} piso.`,
    part: (n, v) => `${n} na ${v} piso`,
    billWord: "bill",
    coinWord: "coin",
  },
};

export function guidanceText(state, lang) {
  return STRINGS[lang][state] || STRINGS[lang].none;
}

/** Text to speak for a stable, confident result. */
export function resultText(result, labels, lang) {
  const S = STRINGS[lang];
  const n = result.accepted.length;
  if (n === 1) return S.single(labels[result.accepted[0].cls].value);

  // group by class, highest value first
  // (classes with the same value, e.g. paper and polymer 1000, are merged: "two 1000 peso bills")
  const byValue = {};
  for (const c of Object.keys(result.counts)) {
    const k = `${labels[c].type}:${labels[c].value}`;
    byValue[k] = byValue[k] || { n: 0, v: labels[c].value, type: labels[c].type };
    byValue[k].n += result.counts[c];
  }
  const groups = Object.values(byValue).sort((a, b) => b.v - a.v);
  const parts = groups.map((g) => S.part(g.n, g.v, g.type === "coin" ? S.coinWord : S.billWord));
  return `${S.total(result.total)} ${parts.join(", ")}.`;
}
