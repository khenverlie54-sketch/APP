// Recorded voice clips: audio/<lang>/<name>.mp3, played one after another.
// Every function that decides WHAT to say returns null (or a list with a missing clip makes playClips return false),
// so the caller falls back to the phone's own voice. A half-recorded set therefore never leaves the app silent.
//
// One folder per language: audio/fil/ and audio/en/. A language with no folder (or any missing clip) uses the phone's voice.
// Clip names (the same in both folders unless noted):
//   amount-10 ... amount-90          tens        (sampu, dalawampu, ... siyamnapu)
//   amount-100 ... amount-900        hundreds    (isang daan, dalawang daan, ...)
//   amount-1000 ... amount-9000      thousands   (isang libo, dalawang libo, ...)
//   count-1 ... count-10, pesos, atleast, cutnote, cutnote-short
//   fil only: na, bill, kabuuan        en only: total, bill, bills, of                 for "at least 150 pesos. Another bill is cut off."
//   guide-none, guide-edge, guide-overlap, guide-unsure, guide-far, guide-dark, guide-bright
//   app-starting, app-ready, camera-error, torch-on, torch-off
//   move-bill, dir-left, dir-right, dir-up, dir-down, and      ("Move the bill to the right and down")
//   mode-one, mode-all, tally-cleared, tally-undone, tally-restored   (one-at-a-time counting with a running total)

const MAX_PER_DENOMINATION = 10;   // count-1 ... count-10 are recorded
let player = null;                 // created on first use, so this file can also be imported in Node tests
let job = 0;                       // a newer message cancels an older one
const clipUrls = new Map();        // "fil/amount-100" -> Promise<object URL | null>

/**
 * Clips that spell an amount: one clip per non-zero place. 1,550 = amount-1000, amount-500, amount-50.
 * Every total the app can reach is a multiple of 10 (the smallest bill is 20). null = can't be spoken with clips.
 */
export function amountClips(amount) {
  if (!Number.isInteger(amount) || amount <= 0 || amount >= 10000 || amount % 10 !== 0) return null;
  const names = [];
  for (const place of [1000, 100, 10]) {
    const digit = Math.floor(amount / place) % 10;
    if (digit) names.push(`amount-${digit * place}`);
  }
  return names;
}

// "Another bill is cut off. Move the bill to the left." when we know the way, else the general "...move farther away"
function cutNoteClips(result) {
  return result.dirs && result.dirs.length ? ["cutnote-short", ...guidanceClips("edge", result.dirs)] : ["cutnote"];
}

/**
 * Clips for a result in the given language. null = use the device voice.
 * Filipino: kabuuan <amount> pesos, count-2 na <amount> pesos na bill ...
 * English:  total <amount> pesos, count-2 bills of <amount> pesos ...
 */
export function resultClips(result, labels, lang = "fil") {
  const total = amountClips(result.total);
  if (!total) return null;
  const en = lang === "en";
  const partial = result.partial > 0;   // another bill is cut off, so the total is "at least"
  if (result.accepted.length === 1) {
    return partial ? ["atleast", ...total, "pesos", ...cutNoteClips(result)] : [...total, "pesos"];
  }
  const names = [partial ? "atleast" : en ? "total" : "kabuuan", ...total, "pesos"];
  // one phrase per denomination, highest first (classes with the same value are merged)
  const byValue = {};
  for (const c of Object.keys(result.counts)) {
    const l = labels[+c];
    const k = `${l.type}:${l.value}`;
    byValue[k] = byValue[k] || { n: 0, value: l.value, type: l.type };
    byValue[k].n += result.counts[c];
  }
  for (const { n, value, type } of Object.values(byValue).sort((a, b) => b.value - a.value)) {
    const words = amountClips(value);
    if (!words || n > MAX_PER_DENOMINATION) return null;
    if (en) {
      if (type === "coin") return null;               // no coin clips in English
      names.push(`count-${n}`, n > 1 ? "bills" : "bill", "of", ...words, "pesos");
    } else {
      names.push(`count-${n}`, "na", ...words, "pesos");
      if (type !== "coin") names.push("na", "bill");
    }
  }
  if (partial) names.push(...cutNoteClips(result));
  return names;
}

/**
 * One-at-a-time counting: "150 pesos. Total 450 pesos."  (frame = what was just read, null = only the running total)
 * The first bill (frame === running) is spoken alone.
 */
export function tallyClips(frame, running, lang = "fil") {
  const run = amountClips(running);
  if (!run) return null;
  const sayTotal = [lang === "en" ? "total" : "kabuuan", ...run, "pesos"];
  if (frame === null) return sayTotal;
  const one = amountClips(frame);
  if (!one) return null;
  return frame === running ? [...one, "pesos"] : [...one, "pesos", ...sayTotal];
}

/**
 * One clip per guidance message: none, edge, overlap, unsure, far, dark, bright.
 * "Move the bill to the right and down" is built from move-bill, dir-right, and, dir-down.
 */
export function guidanceClips(state, dirs = []) {
  if (state === "edge" && dirs && dirs.length) {
    const names = ["move-bill"];
    dirs.forEach((d, i) => names.push(...(i ? ["and"] : []), `dir-${d}`));
    return names;
  }
  return [`guide-${state}`];
}

/** Every clip name the app can ask for in a language (used to save them all for offline use). */
export function allClipNames(lang = "fil") {
  const names = [];
  for (let d = 1; d <= 9; d++) names.push(`amount-${d * 10}`, `amount-${d * 100}`, `amount-${d * 1000}`);
  for (let n = 1; n <= MAX_PER_DENOMINATION; n++) names.push(`count-${n}`);
  names.push(...(lang === "en" ? ["total", "bill", "bills", "of"] : ["na", "bill", "kabuuan"]));
  names.push("pesos", "atleast", "cutnote", "cutnote-short");
  names.push("app-starting", "app-ready", "camera-error", "torch-on", "torch-off");
  names.push("move-bill", "dir-left", "dir-right", "dir-up", "dir-down", "and");
  names.push("mode-one", "mode-all", "tally-cleared", "tally-undone", "tally-restored");
  for (const s of ["none", "edge", "overlap", "unsure", "far", "dark", "bright"]) names.push(`guide-${s}`);
  return names;
}

// Languages whose audio folder turned out to be empty this session: skip them, so the phone voice answers without delay.
const noClips = new Set();
export function hasClips(lang) {
  return !noClips.has(lang);
}

function getPlayer() {
  return player || (player = new Audio());
}

function loadClip(lang, name) {
  const key = `${lang}/${name}`;
  if (!clipUrls.has(key)) {
    clipUrls.set(key, fetch(`audio/${lang}/${name}.mp3`)
      .then((res) => (res.ok ? res.blob() : null))
      .then((blob) => (blob && blob.size > 0 ? URL.createObjectURL(blob) : null))
      .catch(() => null)
      .then((url) => { if (!url) clipUrls.delete(key); return url; }));   // don't remember a miss: the file may arrive later
  }
  return clipUrls.get(key);
}

/** Fetch every clip once while online, so the service worker keeps them and later playback works offline. */
export async function preloadClips(lang) {
  if (!(await loadClip(lang, "app-ready"))) { noClips.add(lang); return; }   // no recordings for this language
  noClips.delete(lang);
  const names = allClipNames(lang);
  for (let i = 0; i < names.length; i += 6) await Promise.all(names.slice(i, i + 6).map((n) => loadClip(lang, n)));
}

export function stopClips() {
  job++;
  if (player) player.pause();
}

// Call directly inside a tap: phones block sound that doesn't start from one.
// Returns a promise: true when sound is allowed (recorded clips and, if the phone has it, the phone voice), false when blocked.
// An installed app can often play sound without a tap; a browser tab usually can't. The auto-start uses this answer.
export function unlockAudio() {
  const p = getPlayer();
  p.src = "data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==";
  const clips = p.play().then(() => true, () => false);
  if (!window.speechSynthesis) return clips;
  const voice = new Promise((resolve) => {
    const u = new SpeechSynthesisUtterance(" ");
    u.onerror = (e) => resolve(e.error !== "not-allowed");
    u.onend = () => resolve(true);
    setTimeout(() => resolve(true), 500);   // no complaint within half a second = allowed
    try { speechSynthesis.speak(u); } catch { resolve(false); }
  });
  return Promise.all([clips, voice]).then(([a, b]) => a && b);
}

function playOne(url) {
  const p = getPlayer();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(reject, new Error("clip timeout")), 20000);   // never hang on a blocked clip
    const finish = (fn, v) => { clearTimeout(timer); p.onended = p.onpause = p.onerror = null; fn(v); };
    p.onended = () => finish(resolve);
    p.onpause = () => finish(resolve);        // stopClips()
    p.onerror = () => finish(reject, new Error("clip error"));
    p.src = url;
    p.play().catch((e) => finish(reject, e));
  });
}

/**
 * Play the clips in order. Returns true when the message was handled (played, or replaced by a newer message)
 * and false when a clip is missing or can't play, so the caller can use the device voice instead.
 */
export async function playClips(names, lang = "fil") {
  stopClips();
  const mine = job;
  // Load everything first so a missing file never leaves a half-spoken total.
  const loaded = await Promise.all(names.map((n) => loadClip(lang, n)));
  if (mine !== job) return true;
  if (loaded.every((u) => !u)) noClips.add(lang);   // the folder doesn't exist: stop trying
  if (loaded.some((u) => !u)) return false;
  try {
    for (const url of loaded) {
      if (mine !== job) return true;
      await playOne(url);
    }
    return true;
  } catch {
    return mine !== job;
  }
}
