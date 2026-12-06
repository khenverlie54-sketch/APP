import { CONFIG } from "./config.js";
import { Detector } from "./detect.js";
import { reconcileLabels, analyze, Tracker, LightMonitor, classifyLight, guidanceText, resultText, STRINGS } from "./logic.js";
import * as ort from "./lib/ort.wasm.min.mjs";
import { attachGestures } from "./gestures.js";
import { unlockAudio, playClips, stopClips, resultClips, guidanceClips, tallyClips, preloadClips, hasClips } from "./audio.js";

// ---------- onnxruntime-web (served from ./lib so it works offline) ----------
ort.env.wasm.wasmPaths = new URL("./lib/", import.meta.url).href;
// Several threads need a "cross-origin isolated" page. The service worker adds the headers for that (see sw.js),
// and the page reloads once to pick them up. If isolation is not available, fall back to 1 thread.
// On some phones four threads were slower than one (3 s against 1.5 s per frame), so start with two. Try ?threads=1, 2 or 4 to compare.
const threadsParam = Number(new URLSearchParams(location.search).get("threads"));
ort.env.wasm.numThreads = !self.crossOriginIsolated ? 1 : threadsParam > 0 ? threadsParam : Math.min(2, navigator.hardwareConcurrency || 2);

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const el = {
  start: $("start"), startBtn: $("startBtn"), app: $("app"), banner: $("banner"),
  stage: $("stage"), frame: $("frame"), video: $("video"), overlay: $("overlay"),
  total: $("total"), message: $("message"), meta: $("meta"), live: $("live"),
  tapZone: $("tapZone"), autoNote: $("autoNote"), autoStartToggle: $("autoStartToggle"), repeat: $("repeat"), torch: $("torch"), langBtn: $("langBtn"), modeBtn: $("modeBtn"), undo: $("undo"), clear: $("clear"),
  settingsBtn: $("settingsBtn"), settings: $("settings"), langSelect: $("langSelect"),
  voiceSelect: $("voiceSelect"), themeSelect: $("themeSelect"), autoToggle: $("autoToggle"), boxToggle: $("boxToggle"),
  exportBtn: $("exportBtn"), clearBtn: $("clearBtn"), logInfo: $("logInfo"),
  offlineInfo: $("offlineInfo"), ver: $("ver"),
};

// ---------- settings (localStorage can fail in private mode, so wrap it) ----------
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
};
const settings = {
  lang: store.get("pc_lang", "en"),
  voice: store.get("pc_voice", "app"),   // "app" | "reader"
  auto: store.get("pc_auto", true),
  autostart: store.get("pc_autostart", true),   // count down on the start screen and start by itself
  boxes: store.get("pc_boxes", true),
  theme: store.get("pc_theme", "auto"), // "auto" | "light" | "dark"
  mode: store.get("pc_mode", "all"),    // "all" = every bill in view at once | "one" = one bill at a time with a running total
};
const tally = { total: 0, stack: [], backup: null };   // backup = what Clear removed, so a stray swipe can be undone   // running total in one-at-a-time mode (kept in memory only, so an old total never greets the user)
const trackerConfig = () => ({ ...CONFIG, oneAtATime: settings.mode === "one" });

function applyTheme() {
  if (settings.theme === "light" || settings.theme === "dark") document.documentElement.dataset.theme = settings.theme;
  else delete document.documentElement.dataset.theme;
}

// ---------- state ----------
const params = new URLSearchParams(location.search);
let demo = params.get("demo") === "1";
let labels = [];
let modelChecked = false;
let labelsFromModel = false;   // labels.json was wrong for this model, class names came from the model file
let startTapped = false;   // never reload the page once the user has pressed Start
const lightMon = new LightMonitor(CONFIG);
const DEBUG = new URLSearchParams(location.search).has("debug");   // ?debug=1 shows class names on the boxes and timings
if (DEBUG) document.body.classList.add("debug");
let detector = null;
let tracker = new Tracker(trackerConfig());
let running = false;
let scanRequested = null;   // { t } when the Scan button was pressed
let sceneStart = null;      // when bills first appeared (for time-to-identify)
let lastSpoken = "";
let stream = null;
let videoTrack = null;
let torchOn = false;
let voices = [];

// ---------- speech ----------
function loadVoices() { voices = window.speechSynthesis ? speechSynthesis.getVoices() : []; }
if (window.speechSynthesis) {
  loadVoices();
  speechSynthesis.addEventListener("voiceschanged", loadVoices);
}

function pickVoice() {
  const prefs = STRINGS[settings.lang].speechLang;
  const match = (x, want) => x.lang.toLowerCase().replace("_", "-").startsWith(want);
  for (const p of prefs) {
    const want = p.toLowerCase();
    // A voice saved on the phone works offline. Online-only voices go silent without internet, so try those last.
    const v = voices.find((x) => x.localService && match(x, want)) || voices.find((x) => match(x, want));
    if (v) return v;
  }
  return null;
}

let lastClips = null;   // the recorded-clip version of lastSpoken (or null)
let sayId = 0;
function say(text, clips = null) {
  lastSpoken = text;
  lastClips = clips;
  el.live.textContent = "";
  if (settings.voice === "reader") {
    // Let TalkBack / VoiceOver read it; clear then set so repeats are announced again
    setTimeout(() => { el.live.textContent = text; }, 30);
    return;
  }
  const id = ++sayId;
  if (clips && CONFIG.audioLangs.includes(settings.lang) && hasClips(settings.lang)) {
    // Recorded voice. If any clip is missing, say the same thing with the phone's voice instead.
    clearTimeout(speakTimer);
    try { window.speechSynthesis && speechSynthesis.cancel(); } catch { /* ignore */ }
    speechInfo = "recorded clips";
    playClips(clips, settings.lang).then((ok) => {
      if (!ok && id === sayId) { speechInfo = "clips missing, using phone voice"; speakWithVoice(text, 0); }
    });
    return;
  }
  stopClips();
  speakWithVoice(text, 0);
}

// Chrome on Android sometimes stops speaking after a few uses: an utterance is dropped when cancel() and speak()
// happen at the same moment, when the utterance object is garbage collected, or when the engine is left paused.
// So: keep a reference, give cancel() a moment, resume a paused engine, and retry once if nothing starts.
let currentUtterance = null;
let speechInfo = "not used yet";   // shown in the ?debug=1 pill
let speakTimer = null;
function speakWithVoice(text, attempt) {
  const synth = window.speechSynthesis;
  if (!synth) return;
  clearTimeout(speakTimer);
  const busy = synth.speaking || synth.pending;
  if (busy) synth.cancel();
  if (synth.paused) synth.resume();
  speakTimer = setTimeout(() => {
    const u = new SpeechSynthesisUtterance(text);
    const v = pickVoice();
    if (v) { u.voice = v; u.lang = v.lang; } else { u.lang = STRINGS[settings.lang].speechLang[0]; }
    u.rate = 0.95;
    let started = false;
    speechInfo = `asked (${v ? v.name : "default voice"})`;
    u.onstart = () => { started = true; speechInfo = `speaking (${v ? v.name : "default voice"})`; };
    u.onend = () => { speechInfo = "finished"; };
    u.onerror = (e) => {
      speechInfo = `error: ${e.error}`;
      if (e.error !== "canceled" && e.error !== "interrupted" && attempt < 1) speakWithVoice(text, attempt + 1);
    };
    currentUtterance = u;   // keep it alive until it finishes
    synth.speak(u);
    // Nothing started after a second: the engine is stuck. Reset it and say it again, once.
    setTimeout(() => {
      if (!started && currentUtterance === u) speechInfo = "engine did not start";
      if (!started && currentUtterance === u && attempt < 1) { synth.cancel(); speakWithVoice(text, attempt + 1); }
    }, 2000);
  }, busy ? 120 : 0);
}

function applyVoiceMode() {
  el.live.setAttribute("aria-live", settings.voice === "reader" ? "assertive" : "off");
}

function vibrate(p) { try { navigator.vibrate && navigator.vibrate(p); } catch { /* ignore */ } }

// ---------- UI helpers ----------
function setMessage(text, kind) {
  el.message.textContent = text;
  el.message.className = "message" + (kind === "guide" ? " guide" : "");
}
function setTotal(n) {
  if (n === null) { el.total.textContent = "—"; el.total.className = "total idle"; }
  else {
    el.total.textContent = "";
    const cur = document.createElement("span");
    cur.className = "cur";
    cur.textContent = "₱";
    el.total.append(cur, n.toLocaleString("en-PH"));
    el.total.className = "total";
  }
}

function layoutFrame() {
  const vw = el.video.videoWidth || 640, vh = el.video.videoHeight || 480;
  const sw = el.stage.clientWidth, sh = el.stage.clientHeight;
  const ar = vw / vh;
  let w = sw, h = sw / ar;
  if (h > sh) { h = sh; w = sh * ar; }
  el.frame.style.width = Math.floor(w) + "px";
  el.frame.style.height = Math.floor(h) + "px";
  el.overlay.width = vw;
  el.overlay.height = vh;
}

function drawOverlay(result, w, h) {
  const c = el.overlay, g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (!settings.boxes || !result) return;
  const lw = Math.max(3, Math.round(w / 160));
  const fs = Math.max(16, Math.round(w / 22));
  g.lineWidth = lw;
  g.font = `bold ${fs}px system-ui, sans-serif`;
  g.textBaseline = "top";
  const cut = new Set(result.cutOff || []);
  const all = [...result.accepted, ...(result.cutOff || []), ...result.uncertain];
  const rr = (x, y, w2, h2, r) => { g.beginPath(); g.roundRect ? g.roundRect(x, y, w2, h2, r) : g.rect(x, y, w2, h2); };
  for (const d of all) {
    const isCut = cut.has(d);
    const ok = d.score >= CONFIG.confThreshold && !isCut;
    const color = isCut ? "#ea4335" : ok ? "#34a853" : "#fbbc04";   // green = confident, red = cut off, amber = unsure
    g.strokeStyle = color;
    rr(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1, lw * 3);
    g.stroke();
    const text = `${DEBUG ? labels[d.cls].name : labels[d.cls].value} ${Math.round(d.score * 100)}%`;
    const tw = g.measureText(text).width + 16;
    g.fillStyle = isCut ? "#c5221f" : ok ? "#188038" : "#fbbc04";
    rr(d.x1, d.y1, tw, fs + 10, lw * 2);
    g.fill();
    g.fillStyle = ok || isCut ? "#ffffff" : "#202124";
    g.fillText(text, d.x1 + 8, d.y1 + 5);
  }
}

// ?debug=1: state, frame size, where any cut-off boxes sit (percent of the frame), and what the voice engine is doing
function debugLine(result, w, h) {
  const pc = (v) => Math.round(v * 100);
  const cut = (result.cutOff || []).map((d) => `[${pc(d.x1 / w)}-${pc(d.x2 / w)}% x ${pc(d.y1 / h)}-${pc(d.y2 / h)}% ${Math.round(d.score * 100)}]`).join(" ");
  const synth = window.speechSynthesis;
  const voiceBit = synth ? `${synth.getVoices().length} voices, ${settings.voice === "reader" ? "SCREEN READER MODE" : speechInfo}` : "NO speechSynthesis";
  return `${result.state} ${w}x${h}${cut ? " cut " + cut : ""}${result.dirs && result.dirs.length ? " -> move bill " + result.dirs.join("+") : ""} | voice: ${voiceBit}`;
}

// ---------- research log (for thesis evaluation) ----------
const LOG_KEY = "pc_log";
function logEntry(entry) {
  const log = store.get(LOG_KEY, []);
  log.push(entry);
  if (log.length > 3000) log.splice(0, log.length - 3000);
  store.set(LOG_KEY, log);
  updateLogInfo();
}
function updateLogInfo() {
  const n = store.get(LOG_KEY, []).length;
  el.logInfo.textContent = `${n} announcement${n === 1 ? "" : "s"} logged on this device.`;
}
function exportCsv() {
  const log = store.get(LOG_KEY, []);
  const head = ["time", "mode", "state", "total_php", "breakdown", "infer_ms", "wait_ms", "lang", "demo", "truth_php"];
  const rows = log.map((e) => [e.time, e.mode, e.state, e.total, `"${e.breakdown}"`, e.inferMs, e.waitMs, e.lang, e.demo ? 1 : 0, ""]);
  const csv = [head.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = `pesocount-log-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a); a.click(); a.remove();
}

// ---------- events from the tracker ----------
function handle(ev, mode, ms, waitMs) {
  if (ev.type === "already") {
    // Scan pressed while the counted bill is still in view: read the total again instead of counting it twice
    sayTally();
    return;
  }
  if (ev.type === "result") {
    let text = resultText(ev.result, labels, settings.lang);
    let clips = resultClips(ev.result, labels, settings.lang);
    if (settings.mode === "one") {
      tally.stack.push(ev.result.total);
      tally.total += ev.result.total;
      const S = STRINGS[settings.lang];
      text = tally.total === ev.result.total ? S.single(ev.result.total) : `${S.single(ev.result.total)} ${S.total(tally.total)}`;
      clips = tallyClips(ev.result.total, tally.total, settings.lang);
      setTotal(tally.total);
    } else {
      setTotal(ev.result.total);
    }
    setMessage(text);
    say(text, clips);
    vibrate(80);
    const breakdown = Object.keys(ev.result.counts).map((c) => `${ev.result.counts[c]}x${labels[c].value}`).join(" ");
    logEntry({ time: new Date().toISOString(), mode, state: "ok", total: ev.result.total, breakdown,
      inferMs: Math.round(ms), waitMs: Math.round(waitMs), lang: settings.lang, demo });
  } else {
    const text = guidanceText(ev.state, settings.lang, ev.dirs);
    setMessage(text, "guide");
    setTotal(settings.mode === "one" && tally.stack.length ? tally.total : null); // no valid total while the app is asking the user to fix something (the running total stays)
    say(text, guidanceClips(ev.state, ev.dirs));
    if (mode === "scan") {
      logEntry({ time: new Date().toISOString(), mode, state: ev.state, total: "", breakdown: "",
        inferMs: Math.round(ms), waitMs: Math.round(waitMs), lang: settings.lang, demo });
    }
  }
}

// ---------- one-at-a-time counting ----------
function sayTally() {
  const S = STRINGS[settings.lang];
  const text = tally.stack.length ? S.total(tally.total) : S.tallyCleared;
  setMessage(text);
  say(text, tally.stack.length ? tallyClips(null, tally.total, settings.lang) : ["tally-cleared"]);
}
function applyMode() {
  const one = settings.mode === "one";
  document.body.classList.toggle("tally", one);
  el.undo.hidden = !one;
  el.clear.hidden = !one;
  el.modeBtn.textContent = one ? "1×1" : "ALL";
  el.modeBtn.setAttribute("aria-pressed", String(one));
  el.modeBtn.setAttribute("aria-label", one ? "Counting one bill at a time. Tap to count all bills at once." : "Counting all bills at once. Tap to count one bill at a time.");
  tracker = new Tracker(trackerConfig());
}
function toggleMode() {
  settings.mode = settings.mode === "one" ? "all" : "one";
  store.set("pc_mode", settings.mode);
  tally.total = 0; tally.stack.length = 0; tally.backup = null;
  applyMode();
  setTotal(null);
  const one = settings.mode === "one";
  const text = STRINGS[settings.lang][one ? "modeOne" : "modeAll"];
  setMessage(text);
  vibrate([60, 40, 60]);
  say(text, [one ? "mode-one" : "mode-all"]);
}
function undoLast() {
  const S = STRINGS[settings.lang];
  if (!tally.stack.length && tally.backup) {
    // Undo right after Clear: bring the old total back
    tally.stack = tally.backup; tally.backup = null;
    tally.total = tally.stack.reduce((a, b) => a + b, 0);
    setTotal(tally.total);
    const text = `${S.tallyRestored} ${S.total(tally.total)}`;
    setMessage(text);
    const run = tallyClips(null, tally.total, settings.lang);
    say(text, run && ["tally-restored", ...run]);
    return;
  }
  if (!tally.stack.length) { sayTally(); return; }
  tally.total -= tally.stack.pop();
  setTotal(tally.stack.length ? tally.total : null);
  if (!tally.stack.length) { setMessage(S.tallyCleared); say(S.tallyCleared, ["tally-cleared"]); return; }
  const text = `${S.tallyUndone} ${S.total(tally.total)}`;
  setMessage(text);
  const run = tallyClips(null, tally.total, settings.lang);
  say(text, run && ["tally-undone", ...run]);
}
function clearTally() {
  tally.backup = tally.stack.length ? tally.stack : null;
  tally.total = 0; tally.stack = [];
  setTotal(null);
  const text = STRINGS[settings.lang].tallyCleared;
  setMessage(text);
  vibrate(60);
  say(text, ["tally-cleared"]);
}
el.modeBtn.addEventListener("click", toggleMode);
el.undo.addEventListener("click", undoLast);
el.clear.addEventListener("click", clearTally);

// ---------- demo detector (no model needed) ----------
const demoStart = performance.now();
function demoDetect(w, h) {
  const t = ((performance.now() - demoStart) / 1000) % 30;
  const bill = (cx, cy, bw, bh, cls, score) => ({
    x1: cx - bw / 2, y1: cy - bh / 2, x2: cx + bw / 2, y2: cy + bh / 2, cls, score });
  const iBill = labels.findIndex((l) => l.value === 100) >= 0 ? labels.findIndex((l) => l.value === 100) : 0;
  const iFifty = labels.findIndex((l) => l.value === 50) >= 0 ? labels.findIndex((l) => l.value === 50) : 0;
  let dets = [];
  if (t < 4) dets = [];
  else if (t < 10) dets = [bill(w * 0.3, h * 0.5, w * 0.4, h * 0.25, iBill, 0.93), bill(w * 0.72, h * 0.5, w * 0.4, h * 0.25, iFifty, 0.9)];
  else if (t < 14) dets = [];
  else if (t < 18) dets = [bill(w * 0.1, h * 0.5, w * 0.25, h * 0.25, iBill, 0.9)];
  else if (t < 22) dets = [bill(w * 0.4, h * 0.5, w * 0.4, h * 0.25, iBill, 0.9), bill(w * 0.55, h * 0.52, w * 0.4, h * 0.25, iFifty, 0.88)];
  else if (t < 26) dets = [bill(w * 0.5, h * 0.5, w * 0.4, h * 0.25, iBill, 0.45)];
  else dets = [bill(w * 0.5, h * 0.5, w * 0.06, h * 0.04, iBill, 0.9)];
  const forced = params.get("light");
  const light = forced === "dark" ? { mean: 15, blown: 0 } : forced === "bright" ? { mean: 235, blown: 0.6 } : { mean: 120, blown: 0 };
  return { dets, ms: 4, light };
}

// ---------- main loop ----------
async function loop() {
  if (!running) return;
  try {
    if (!document.hidden) {
      const hasVideo = el.video.videoWidth > 0;
      const w = hasVideo ? el.video.videoWidth : 640;
      const h = hasVideo ? el.video.videoHeight : 480;
      if (hasVideo || demo) {
        const { dets, ms, nc, light: ls, preMs, infMs } = demo ? demoDetect(w, h) : await detector.detect(el.video, w, h);
        if (!demo && !modelChecked) {
          modelChecked = true;
          if (nc !== labels.length) {
            // model and labels.json come from different training runs: any total would be wrong, so stop
            const msg = `Model has ${nc} classes but model/labels.json lists ${labels.length}. Use the labels.json that came with this model, then clear site data and reload.`;
            running = false;
            el.banner.hidden = false;
            el.banner.textContent = msg;
            setMessage(msg, "guide");
            return;
          }
        }
        const light = ls ? lightMon.push(classifyLight(ls, CONFIG)) : "ok";
        const result = analyze(dets, w, h, labels, CONFIG, light);
        const now = performance.now();

        if (result.state === "none") sceneStart = null;
        else if (sceneStart === null) sceneStart = now;

        drawOverlay(result, w, h);
        el.meta.textContent = `${result.accepted.length} bill${result.accepted.length === 1 ? "" : "s"}${result.partial ? ` (+${result.partial} cut off)` : ""}, ${Math.round(ms)} ms` + (DEBUG && ls ? `, light ${Math.round(ls.mean)}` + (infMs !== undefined ? `, prep ${Math.round(preMs)} run ${Math.round(infMs)}, threads ${ort.env.wasm.numThreads}` : "") + (labelsFromModel ? ", labels fixed from model" : "") : "") + (DEBUG ? "\n" + debugLine(result, w, h) : "");

        if (scanRequested) {
          const ev = tracker.manual(result);
          handle(ev, "scan", ms, now - scanRequested.t);
          scanRequested = null;
        } else if (settings.auto) {
          const ev = tracker.update(result, now);
          if (ev) handle(ev, "auto", ms, sceneStart === null ? 0 : now - sceneStart);
        }
      }
    }
  } catch (err) {
    console.error(err);
    el.meta.textContent = "Detection error: " + err.message;
  }
  setTimeout(loop, CONFIG.loopDelayMs);
}

// ---------- startup ----------
async function openCamera() {
  // Ask for a picture shaped like the screen, so a phone held upright gets a tall camera view.
  const portrait = window.innerHeight > window.innerWidth;
  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: portrait ? 720 : 1280 },
      height: { ideal: portrait ? 1280 : 720 },
    },
    audio: false,
  });
  el.video.srcObject = stream;
  await el.video.play();
  videoTrack = stream.getVideoTracks()[0];
  const caps = videoTrack.getCapabilities ? videoTrack.getCapabilities() : {};
  if (caps.torch) el.torch.hidden = false;
  layoutFrame();
  try { if (navigator.wakeLock) await navigator.wakeLock.request("screen"); } catch { /* ignore */ }
}

async function loadLabels() {
  const res = await fetch(CONFIG.labelsPath);
  if (!res.ok) throw new Error("labels.json not found");
  labels = (await res.json()).classes;
}

async function checkOffline() {
  try {
    const needed = [CONFIG.modelPath, "lib/ort-wasm-simd-threaded.wasm", "lib/ort.wasm.min.mjs", "app.js"];
    let ok = true;
    for (const n of needed) { if (!(await caches.match(n))) ok = false; }
    el.offlineInfo.textContent = ok ? "Offline ready: app and model are saved on this device." : "Offline files are still saving. Keep this page open once while online.";
  } catch { el.offlineInfo.textContent = ""; }
}

async function start() {
  el.start.hidden = true;
  el.app.hidden = false;
  // Speak inside the tap so iOS allows later speech. "Ready" is spoken once the model and camera are up.
  say(STRINGS[settings.lang].starting, ["app-starting"]);
  setTotal(null);
  setMessage("Loading…");

  try { await loadLabels(); } catch (e) { setMessage("Could not load model/labels.json"); return; }

  try { await openCamera(); }
  catch (e) {
    console.error(e);
    if (!demo) { setMessage(STRINGS[settings.lang].cameraError, "guide"); say(STRINGS[settings.lang].cameraError, ["camera-error"]); return; }
  }

  if (!demo) {
    try {
      detector = new Detector(ort, CONFIG);
      await detector.load(CONFIG.modelPath);
      // The model knows its own class names. If labels.json is from another run (or an old cached copy), trust the model.
      const rec = reconcileLabels(labels, detector.modelNames);
      if (rec.changed) { console.warn("labels.json did not match the model; using the model's class names", rec.labels); labels = rec.labels; labelsFromModel = true; }
    } catch (e) {
      console.error(e);
      demo = true; // no model yet: fall back to demo so the app can still be tried
    }
  }
  if (demo) {
    el.banner.hidden = false;
    el.banner.textContent = STRINGS[settings.lang].noModel;
  }

  if (!window.speechSynthesis && !demo) {
    // In-app browsers (Messenger, Facebook, Instagram...) have no phone voice and run slower. Recorded clips still play, but the person helping should know.
    el.banner.hidden = false;
    el.banner.textContent = "This browser cannot speak and runs slowly. Open this page in Chrome (menu, then Open in browser).";
  }

  setMessage("Ready. Tap anywhere to scan.");
  if (demo) say(STRINGS[settings.lang].noModel);   // tell the user the results are not real
  else say(STRINGS[settings.lang].welcome, ["app-ready"]);
  running = true;
  loop();
  checkOffline();
}

// ---------- wiring ----------
// ---------- starting (a tap anywhere on the start screen, or by itself after a short countdown) ----------
let autoTimer = null;
function go() {
  startTapped = true;
  clearInterval(autoTimer);
  el.autoNote.textContent = "";
  start();
  // After the model is loading, save the recorded clips for offline use
  setTimeout(() => CONFIG.audioLangs.forEach((l) => preloadClips(l)), 4000);
}
function beginStart(auto) {
  if (startTapped) return;
  const allowed = unlockAudio();   // must be called inside the tap: phones block sound that doesn't start from one
  if (!auto) { go(); return; }
  // Started by the timer, not a tap: only go on if the phone lets us make sound. A silent app is no use to a blind user.
  allowed.then((ok) => { if (ok) go(); else needTap(); });
}
function needTap() {
  clearInterval(autoTimer);
  el.autoNote.textContent = "Tap anywhere on the screen to start.";
}
function scheduleAutoStart() {
  let left = CONFIG.autoStartSeconds;
  el.autoNote.textContent = `Starting in ${left} seconds. Tap anywhere to start now.`;
  autoTimer = setInterval(() => {
    left--;
    if (left <= 0) { clearInterval(autoTimer); beginStart(true); }
  }, 1000);
}
el.start.addEventListener("click", () => beginStart(false));   // the Start button is inside, so one listener covers both
function scanNow() {
  if (!running) return;
  scanRequested = { t: performance.now() };
  vibrate(30);
  setMessage("Scanning…");
}
// The whole camera and result area is the scan button. Hold, swipe and the rest: see gestures.js
attachGestures(el.tapZone, {
  tap: scanNow,
  hold: toggleMode,
  right: () => { if (lastSpoken) say(lastSpoken, lastClips); },
  left: () => { if (settings.mode === "one") undoLast(); },
  up: () => { if (settings.mode === "one") clearTally(); },
  down: () => { if (!el.torch.hidden) el.torch.click(); },
});
if (DEBUG) el.meta.addEventListener("click", () => say(STRINGS[settings.lang].total(150)));   // debug: tap the pill to test the voice
el.repeat.addEventListener("click", () => {
  if (lastSpoken) say(lastSpoken, lastClips);
});
el.torch.addEventListener("click", async () => {
  if (!videoTrack) return;
  try {
    torchOn = !torchOn;
    await videoTrack.applyConstraints({ advanced: [{ torch: torchOn }] });
    say(torchOn ? STRINGS[settings.lang].torchOn : STRINGS[settings.lang].torchOff, [torchOn ? "torch-on" : "torch-off"]);
  } catch { torchOn = false; }
});

function refreshLangBtn() { el.langBtn.textContent = settings.lang === "en" ? "EN" : "FIL"; }
el.langBtn.addEventListener("click", () => {
  settings.lang = settings.lang === "en" ? "fil" : "en";
  store.set("pc_lang", settings.lang);
  refreshLangBtn();
  el.langSelect.value = settings.lang;
  say(settings.lang === "en" ? "English" : "Filipino");
});

el.settingsBtn.addEventListener("click", () => {
  el.langSelect.value = settings.lang;
  el.voiceSelect.value = settings.voice;
  el.themeSelect.value = settings.theme;
  el.autoToggle.checked = settings.auto;
  el.autoStartToggle.checked = settings.autostart;
  el.boxToggle.checked = settings.boxes;
  el.ver.textContent = "v" + CONFIG.appVersion;
  updateLogInfo();
  checkOffline();
  el.settings.showModal();
});
el.langSelect.addEventListener("change", () => { settings.lang = el.langSelect.value; store.set("pc_lang", settings.lang); refreshLangBtn(); });
el.voiceSelect.addEventListener("change", () => { settings.voice = el.voiceSelect.value; store.set("pc_voice", settings.voice); applyVoiceMode(); });
el.themeSelect.addEventListener("change", () => { settings.theme = el.themeSelect.value; store.set("pc_theme", settings.theme); applyTheme(); });
el.autoStartToggle.addEventListener("change", () => { settings.autostart = el.autoStartToggle.checked; store.set("pc_autostart", settings.autostart); });
el.autoToggle.addEventListener("change", () => { settings.auto = el.autoToggle.checked; store.set("pc_auto", settings.auto); tracker.reset(); });
el.boxToggle.addEventListener("change", () => { settings.boxes = el.boxToggle.checked; store.set("pc_boxes", settings.boxes); if (!settings.boxes) drawOverlay(null); });
el.exportBtn.addEventListener("click", exportCsv);
el.clearBtn.addEventListener("click", () => { store.set(LOG_KEY, []); updateLogInfo(); });

el.video.addEventListener("loadedmetadata", layoutFrame);
window.addEventListener("resize", layoutFrame);
if ("ResizeObserver" in window) new ResizeObserver(layoutFrame).observe(el.stage); // keeps the camera sized when the layout changes
window.addEventListener("orientationchange", () => setTimeout(layoutFrame, 300));
window.addEventListener("beforeunload", () => { if (stream) stream.getTracks().forEach((t) => t.stop()); });

refreshLangBtn();
applyTheme();
applyVoiceMode();
applyMode();
if (settings.autostart && !params.has("noauto")) scheduleAutoStart();
updateLogInfo();

// ---------- offline support ----------
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch((e) => console.warn("Service worker failed:", e));
  navigator.serviceWorker.addEventListener("message", (e) => { if (e.data && e.data.type === "cached") checkOffline(); });
  // Ask the browser not to delete the saved model when the phone runs low on storage (it may refuse; that is fine)
  if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
  // First visit: once the service worker is in control, reload once to get the isolation headers (more threads = faster)
  const reloadForIsolation = () => {
    try {
      if (!self.crossOriginIsolated && navigator.serviceWorker.controller && !running && !startTapped && !sessionStorage.getItem("pc_coi_reload")) {
        sessionStorage.setItem("pc_coi_reload", "1");
        location.reload();
      }
    } catch {}
  };
  navigator.serviceWorker.addEventListener("controllerchange", reloadForIsolation);
  navigator.serviceWorker.ready.then(reloadForIsolation);
}
