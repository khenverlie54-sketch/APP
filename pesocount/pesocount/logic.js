// Framing guidance, result stability and spoken messages.
// Pure functions (no DOM) so they can be unit tested in Node.

import { iou } from "./detect.js";

/**
 * Make sure labels.json belongs to the model. The model file carries its own class names, so when the
 * value at any class index differs (e.g. an old cached labels.json), rebuild the labels from the model.
 * Returns { labels, changed }. Names without a number can't be turned into a value, so labels are kept.
 */
export function reconcileLabels(labels, modelNames) {
  if (!modelNames || !modelNames.length) return { labels, changed: false };
  const fromModel = modelNames.map((n) => {
    const m = /(\d+)/.exec(n);
    return m ? { name: n, value: +m[1], type: /coin|centavo|sentimo/i.test(n) ? "coin" : "bill" } : null;
  });
  if (fromModel.some((c) => !c)) return { labels, changed: false };
  const same = labels.length === fromModel.length && labels.every((c, i) => c.value === fromModel[i].value);
  return same ? { labels, changed: false } : { labels: fromModel, changed: true };
}

/**
 * Which way should the BILL move so a cut-off bill comes fully into view? A bill cut off at the left edge needs to
 * move right, and so on. A bill cut off on two opposite edges is simply too big for the picture (move it farther away).
 */
export function edgeMoves(dets, frameW, frameH, cfg) {
  const mx = frameW * cfg.edgeMargin, my = frameH * cfg.edgeMargin;
  let l = false, r = false, t = false, b = false;
  for (const d of dets) {
    if (d.x1 <= mx) l = true;
    if (d.x2 >= frameW - mx) r = true;
    if (d.y1 <= my) t = true;
    if (d.y2 >= frameH - my) b = true;
  }
  const tooBig = (l && r) || (t && b);
  const dirs = [];
  if (!tooBig) {
    if (l) dirs.push("right");
    if (r) dirs.push("left");
    if (t) dirs.push("down");
    if (b) dirs.push("up");
  }
  return { dirs, tooBig };
}

/**
 * Decide what the current frame means. `labels` is the classes array from labels.json.
 *
 * Only confident detections (score >= confThreshold) are bills. A bill touching the frame edge is "cut off":
 * it is NOT counted, but it no longer blocks the bills that are fully in view. Those are announced as
 * "at least X" with a warning (result.partial = how many bills are cut off). Faint detections only matter
 * when they are big enough to be a bill, so random objects cannot stop a real result.
 */
export function analyze(dets, frameW, frameH, labels, cfg, light = "ok") {
  const frameArea = frameW * frameH;
  const area = (d) => (d.x2 - d.x1) * (d.y2 - d.y1);
  const mx = frameW * cfg.edgeMargin, my = frameH * cfg.edgeMargin;
  const touchesEdge = (d) => d.x1 <= mx || d.y1 <= my || d.x2 >= frameW - mx || d.y2 >= frameH - my;

  const confident = [], uncertain = [];
  for (const d of dets) {
    if (d.score >= cfg.confThreshold) confident.push(d);
    else if (area(d) / frameArea >= cfg.minAreaRatio) uncertain.push(d);   // faint specks are ignored
  }
  // A bill touching the edge counts as complete when the model is very sure of it (cfg.edgeConfidence); a partly
  // visible bill is still one bill, so asking the user to re-centre it every time is only worth it when unsure.
  const edgeSure = cfg.edgeConfidence ?? Infinity;
  const cutOff = confident.filter((d) => touchesEdge(d) && d.score < edgeSure);
  const accepted = confident.filter((d) => !touchesEdge(d) || d.score >= edgeSure);

  // A bill the model is unsure of that touches the edge is most likely a cut-off bill: guide the user, don't just say "unsure"
  const edgeUncertain = uncertain.filter(touchesEdge);
  const edgeSet = [...cutOff, ...edgeUncertain];
  const { dirs } = edgeMoves(edgeSet, frameW, frameH, cfg);

  const counts = {};
  let total = 0;
  for (const d of accepted) {
    counts[d.cls] = (counts[d.cls] || 0) + 1;
    total += labels[d.cls].value;
  }
  const key = Object.keys(counts).sort().map((c) => `${c}x${counts[c]}`).join(",") + (cutOff.length ? "|cut" : "");

  const badLight = light === "dark" || light === "bright";
  const minScore = accepted.length ? Math.min(...accepted.map((d) => d.score)) : 0;
  const base = { accepted, uncertain, cutOff, minScore, dirs, partial: cutOff.length, counts, total, key, empty: confident.length === 0 && uncertain.length === 0 };
  // Bad lighting explains an empty or unsure picture, so say that instead of "no money"
  if (base.empty) return { ...base, state: badLight ? light : "none" };

  // Only a cut-off bill is in view: nothing to announce yet
  if (accepted.length === 0 && edgeSet.length > 0) return { ...base, state: "edge" };

  // Bills lying on top of each other (overlap area relative to the smaller box)
  for (let i = 0; i < confident.length; i++) {
    for (let j = i + 1; j < confident.length; j++) {
      if (overlapRatio(confident[i], confident[j]) > cfg.overlapRatio) return { ...base, state: "overlap" };
    }
  }

  if (uncertain.length > 0) return { ...base, state: edgeUncertain.length > 0 ? "edge" : badLight ? light : "unsure" };

  // Too far away: smallest fully visible bill is a tiny part of the frame
  const smallest = Math.min(...accepted.map(area));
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
    this.runSince = 0;     // when the current stable result first appeared
    this.misses = 0;       // consecutive frames that did not fit the current run (blur, hand shake)
    this.notOkSince = null; // when the picture stopped being a clean result
    this.lastGuidanceAt = -Infinity;
    this.noneSince = null;
    this.lastNoneSpokenAt = -Infinity;
    this.waitEmpty = false; // one-at-a-time mode: a bill was counted, so nothing more counts until the camera sees an empty scene
  }

  /** One-at-a-time mode: a bill that is cut off is never counted, the user is told which way to move it instead. */
  prepare(result) {
    if (this.cfg.oneAtATime && result.state === "ok" && result.partial > 0) return { ...result, state: "edge" };
    return result;
  }

  /** A frame that doesn't fit the current run is forgiven for a few frames, so a shaky hand doesn't restart the count. */
  tolerate() {
    if (this.lastKey !== null && this.misses < (this.cfg.graceFrames || 0)) { this.misses++; return true; }
    return false;
  }

  update(result, now) {
    const cfg = this.cfg;
    result = this.prepare(result);

    if ((result.state === "none" || result.empty) && this.tolerate()) return null;   // a brief dropout, keep the run
    if (result.state === "none" || result.empty) {
      this.misses = 0;
      this.emptyRun++;
      this.run = 0;
      this.lastKey = null;
      if (this.noneSince === null) this.noneSince = now;
      if (this.emptyRun >= cfg.emptyFramesToReset) this.lockedKey = null; // ready for next scene
      if (this.waitEmpty && now - this.noneSince >= (cfg.tallyGapMs ?? 1000)) this.waitEmpty = false;   // the counted bill is gone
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

    if (this.waitEmpty) { this.run = 0; this.lastKey = null; return null; }   // the counted bill is still in view (or being taken away)

    if (result.state === "ok") {
      this.notOkSince = null;
      if (result.key !== this.lastKey && this.tolerate()) return null;   // a one-off different reading
      this.misses = 0;
      if (result.key === this.lastKey) this.run++;
      else { this.lastKey = result.key; this.run = 1; this.runSince = now; }
      // Steady for enough frames AND enough time (slow phones get few frames, fast ones get many).
      // When every bill is read with very high confidence, a shorter hold is enough.
      const fast = result.minScore >= (cfg.fastScore ?? Infinity);
      const needFrames = fast ? cfg.fastFrames : cfg.stableFrames;
      const needMs = (fast ? cfg.fastMs : cfg.stableMs) || 0;
      if (this.run >= needFrames && now - this.runSince >= needMs && result.key !== this.lockedKey) {
        this.lockedKey = result.key;
        if (cfg.oneAtATime) this.waitEmpty = true;
        return { type: "result", result };
      }
      return null;
    }

    // Problem state (edge, overlap, unsure, far)
    if (this.tolerate()) return null;
    this.misses = 0;
    this.run = 0;
    this.lastKey = null;
    if (this.notOkSince === null) this.notOkSince = now;
    // The bill was probably swapped for another one the camera only half-recognises. Without this the old
    // result stays "already announced" and the same value would never be spoken again.
    if (this.lockedKey !== null && cfg.unlockMs && now - this.notOkSince >= cfg.unlockMs) this.lockedKey = null;
    if (this.lockedKey !== null) return null; // user is reading a result; don't interrupt
    const isLight = result.state === "dark" || result.state === "bright";
    const moving = result.state === "edge" && result.dirs && result.dirs.length > 0;   // "move the bill left": the user is acting on it
    const gap = isLight ? (cfg.lightCooldownMs || cfg.guidanceCooldownMs) : moving ? (cfg.dirCooldownMs || cfg.guidanceCooldownMs) : cfg.guidanceCooldownMs;
    if (now - this.lastGuidanceAt >= gap) {
      this.lastGuidanceAt = now;
      return { type: "guidance", state: result.state, dirs: result.dirs };
    }
    return null;
  }

  /** Scan button: always answers immediately from the current frame. */
  manual(result) {
    result = this.prepare(result);
    if (result.state === "ok") {
      if (this.cfg.oneAtATime && this.waitEmpty) return { type: "already", result };   // same bill still in view: don't count it twice
      this.lockedKey = result.key;
      if (this.cfg.oneAtATime) this.waitEmpty = true;
      return { type: "result", result };
    }
    return { type: "guidance", state: result.state, dirs: result.dirs };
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
    starting: "Welcome to Peso Visual. The app is starting. Please wait.",
    welcome: "Peso Visual is ready. Point the camera at your bill and tap anywhere on the screen to scan. Hold the screen to switch between counting one bill at a time and all bills.",
    cameraError: "I could not open the camera. Please allow camera access and reload.",
    noModel: "Demo mode. The detection model was not found, so results are simulated.",
    noBill: "No money detected.",
    torchOn: "Light on.",
    torchOff: "Light off.",
    modeOne: "One bill at a time. I will keep a running total.",
    modeAll: "All bills at once.",
    tallyCleared: "Cleared. Start a new count.",
    tallyUndone: "Last bill removed.",
    tallyRestored: "Restored.",
    total: (t) => `Total ${t} pesos.`,
    single: (v) => `${v} pesos.`,
    part: (n, v, type) => `${n} ${type}${n > 1 ? "s" : ""} of ${v} pesos`,
    moveBill: "Move the bill",
    dirs: { left: "to the left", right: "to the right", up: "up", down: "down" },
    and: "and",
    cutShort: "Another bill is cut off.",
    atLeast: (t) => `At least ${t} pesos.`,
    cutNote: "Another bill is cut off. Move the phone farther away.",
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
    starting: "Maligayang pagdating sa Peso Visual. Nagsisimula ang app. Mangyaring maghintay.",
    welcome: "Handa na ang Peso Visual. Itutok ang camera sa pera at pindutin ang kahit saan sa screen para mag-scan. Pindutin nang matagal ang screen para magpalit sa isa-isang bilang o sabay-sabay na bilang.",
    cameraError: "Hindi ko mabuksan ang camera. Payagan ang camera at i-reload.",
    noModel: "Demo mode. Hindi nahanap ang model, kaya gawa-gawa lang ang resulta.",
    noBill: "Walang nakitang pera.",
    torchOn: "Bukas ang ilaw.",
    torchOff: "Patay ang ilaw.",
    modeOne: "Isa-isang pera. Ililista ko ang kabuuan.",
    modeAll: "Sabay-sabay na pera.",
    tallyCleared: "Nabura na. Simulan ang bagong bilang.",
    tallyUndone: "Naalis ang huling pera.",
    tallyRestored: "Naibalik.",
    total: (t) => `Kabuuan: ${t} piso.`,
    single: (v) => `${v} piso.`,
    part: (n, v) => `${n} na ${v} piso`,
    moveBill: "Ilipat ang pera",
    dirs: { left: "pakaliwa", right: "pakanan", up: "pataas", down: "pababa" },
    and: "at",
    cutShort: "May isa pang perang putol.",
    atLeast: (t) => `Hindi bababa sa ${t} piso.`,
    cutNote: "May isa pang perang putol. Ilayo nang kaunti ang telepono.",
    billWord: "bill",
    coinWord: "coin",
  },
};

/** "Move the bill to the right and down." */
export function moveText(lang, dirs) {
  const S = STRINGS[lang];
  return `${S.moveBill} ${dirs.map((d) => S.dirs[d]).join(` ${S.and} `)}.`;
}

export function guidanceText(state, lang, dirs = []) {
  const S = STRINGS[lang];
  // "Move the bill to the right and down." when we know which way; otherwise the general message
  if (state === "edge" && dirs && dirs.length) return moveText(lang, dirs);
  return S[state] || S.none;
}

/** Text to speak for a stable, confident result. A cut-off bill turns the total into "at least X" plus a warning. */
export function resultText(result, labels, lang) {
  const S = STRINGS[lang];
  const n = result.accepted.length;
  const partial = result.partial > 0;
  // Tell the user which way to move the cut-off bill when we know, otherwise just to move farther away
  const note = result.dirs && result.dirs.length ? `${S.cutShort} ${moveText(lang, result.dirs)}` : S.cutNote;
  if (n === 1) {
    const v = labels[result.accepted[0].cls].value;
    return partial ? `${S.atLeast(v)} ${note}` : S.single(v);
  }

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
  const head = partial ? S.atLeast(result.total) : S.total(result.total);
  return `${head} ${parts.join(", ")}.${partial ? " " + note : ""}`;
}
