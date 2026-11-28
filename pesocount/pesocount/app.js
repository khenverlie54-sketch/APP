import { CONFIG } from "./config.js";
import { Detector } from "./detect.js";
import { analyze, Tracker, LightMonitor, classifyLight, guidanceText, resultText, STRINGS } from "./logic.js";
import * as ort from "./lib/ort.wasm.min.mjs";

// ---------- onnxruntime-web (served from ./lib so it works offline) ----------
ort.env.wasm.wasmPaths = new URL("./lib/", import.meta.url).href;
// Several threads need a "cross-origin isolated" page. The service worker adds the headers for that (see sw.js),
// and the page reloads once to pick them up. If isolation is not available, fall back to 1 thread.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const el = {
  start: $("start"), startBtn: $("startBtn"), app: $("app"), banner: $("banner"),
  stage: $("stage"), frame: $("frame"), video: $("video"), overlay: $("overlay"),
  total: $("total"), message: $("message"), meta: $("meta"), live: $("live"),
  scan: $("scan"), repeat: $("repeat"), torch: $("torch"), langBtn: $("langBtn"),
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
  boxes: store.get("pc_boxes", true),
  theme: store.get("pc_theme", "auto"), // "auto" | "light" | "dark"
};

function applyTheme() {
  if (settings.theme === "light" || settings.theme === "dark") document.documentElement.dataset.theme = settings.theme;
  else delete document.documentElement.dataset.theme;
}

// ---------- state ----------
const params = new URLSearchParams(location.search);
let demo = params.get("demo") === "1";
let labels = [];
let modelChecked = false;
let startTapped = false;   // never reload the page once the user has pressed Start
const lightMon = new LightMonitor(CONFIG);
const DEBUG = new URLSearchParams(location.search).has("debug");   // ?debug=1 shows class names on the boxes
let detector = null;
let tracker = new Tracker(CONFIG);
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
  for (const p of prefs) {
    const want = p.toLowerCase();
    const v = voices.find((x) => x.lang.toLowerCase().replace("_", "-").startsWith(want));
    if (v) return v;
  }
  return null;
}

function say(text) {
  lastSpoken = text;
  el.live.textContent = "";
  if (settings.voice === "reader") {
    // Let TalkBack / VoiceOver read it; clear then set so repeats are announced again
    setTimeout(() => { el.live.textContent = text; }, 30);
    return;
  }
  if (!window.speechSynthesis) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  const v = pickVoice();
  if (v) { u.voice = v; u.lang = v.lang; } else { u.lang = STRINGS[settings.lang].speechLang[0]; }
  u.rate = 0.95;
  speechSynthesis.speak(u);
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
  const all = [...result.accepted, ...result.uncertain];
  const rr = (x, y, w2, h2, r) => { g.beginPath(); g.roundRect ? g.roundRect(x, y, w2, h2, r) : g.rect(x, y, w2, h2); };
  for (const d of all) {
    const ok = d.score >= CONFIG.confThreshold;
    const color = ok ? "#34a853" : "#fbbc04";   // green = confident, amber = unsure
    g.strokeStyle = color;
    rr(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1, lw * 3);
    g.stroke();
    const text = `${DEBUG ? labels[d.cls].name : labels[d.cls].value} ${Math.round(d.score * 100)}%`;
    const tw = g.measureText(text).width + 16;
    g.fillStyle = ok ? "#188038" : "#fbbc04";
    rr(d.x1, d.y1, tw, fs + 10, lw * 2);
    g.fill();
    g.fillStyle = ok ? "#ffffff" : "#202124";
    g.fillText(text, d.x1 + 8, d.y1 + 5);
  }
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
  if (ev.type === "result") {
    const text = resultText(ev.result, labels, settings.lang);
    setTotal(ev.result.total);
    setMessage(text);
    say(text);
    vibrate(80);
    const breakdown = Object.keys(ev.result.counts).map((c) => `${ev.result.counts[c]}x${labels[c].value}`).join(" ");
    logEntry({ time: new Date().toISOString(), mode, state: "ok", total: ev.result.total, breakdown,
      inferMs: Math.round(ms), waitMs: Math.round(waitMs), lang: settings.lang, demo });
  } else {
    const text = guidanceText(ev.state, settings.lang);
    setMessage(text, "guide");
    setTotal(null); // no valid total while the app is asking the user to fix something
    say(text);
    if (mode === "scan") {
      logEntry({ time: new Date().toISOString(), mode, state: ev.state, total: "", breakdown: "",
        inferMs: Math.round(ms), waitMs: Math.round(waitMs), lang: settings.lang, demo });
    }
  }
}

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
        el.meta.textContent = `${result.accepted.length} bill${result.accepted.length === 1 ? "" : "s"}, ${Math.round(ms)} ms` + (DEBUG && ls ? `, light ${Math.round(ls.mean)}` + (infMs !== undefined ? `, prep ${Math.round(preMs)} run ${Math.round(infMs)}, threads ${ort.env.wasm.numThreads}` : "") : "");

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
  // Speak inside the tap so iOS allows later speech
  say(STRINGS[settings.lang].welcome);
  setTotal(null);
  setMessage("Loading…");

  try { await loadLabels(); } catch (e) { setMessage("Could not load model/labels.json"); return; }

  try { await openCamera(); }
  catch (e) {
    console.error(e);
    if (!demo) { setMessage(STRINGS[settings.lang].cameraError, "guide"); say(STRINGS[settings.lang].cameraError); return; }
  }

  if (!demo) {
    try {
      detector = new Detector(ort, CONFIG);
      await detector.load(CONFIG.modelPath);
    } catch (e) {
      console.error(e);
      demo = true; // no model yet: fall back to demo so the app can still be tried
    }
  }
  if (demo) {
    el.banner.hidden = false;
    el.banner.textContent = STRINGS[settings.lang].noModel;
  }

  setMessage("Ready. Hold the bills in front of the camera.");
  running = true;
  loop();
  checkOffline();
}

// ---------- wiring ----------
el.startBtn.addEventListener("click", () => { startTapped = true; start(); });
el.scan.addEventListener("click", () => {
  if (!running) return;
  scanRequested = { t: performance.now() };
  setMessage("Scanning…");
});
el.repeat.addEventListener("click", () => {
  if (lastSpoken) say(lastSpoken);
});
el.torch.addEventListener("click", async () => {
  if (!videoTrack) return;
  try {
    torchOn = !torchOn;
    await videoTrack.applyConstraints({ advanced: [{ torch: torchOn }] });
    say(torchOn ? STRINGS[settings.lang].torchOn : STRINGS[settings.lang].torchOff);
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
  el.boxToggle.checked = settings.boxes;
  el.ver.textContent = "v" + CONFIG.appVersion;
  updateLogInfo();
  checkOffline();
  el.settings.showModal();
});
el.langSelect.addEventListener("change", () => { settings.lang = el.langSelect.value; store.set("pc_lang", settings.lang); refreshLangBtn(); });
el.voiceSelect.addEventListener("change", () => { settings.voice = el.voiceSelect.value; store.set("pc_voice", settings.voice); applyVoiceMode(); });
el.themeSelect.addEventListener("change", () => { settings.theme = el.themeSelect.value; store.set("pc_theme", settings.theme); applyTheme(); });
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
