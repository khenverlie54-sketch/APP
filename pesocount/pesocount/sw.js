// Peso Visual service worker.
// Heavy, rarely-changing files (model, onnx runtime) are cache-first.
// App files are stale-while-revalidate, so edits show up on the next reload.
// If you change model/banknotes.onnx or anything in lib/, bump CACHE_VERSION.

const CACHE_VERSION = "pesocount-v18";

const ASSETS = [
  "./",
  "index.html",
  "styles.css",
  "app.js",
  "detect.js",
  "logic.js",
  "audio.js",
  "gestures.js",
  "config.js",
  "manifest.webmanifest",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "icons/icon-maskable-512.png",
  "lib/ort.wasm.min.mjs",
  "lib/ort-wasm-simd-threaded.mjs",
  "lib/ort-wasm-simd-threaded.wasm",
  "model/labels.json",
  "model/banknotes.onnx",
];

const HEAVY = (url) => url.pathname.includes("/lib/") || url.pathname.includes("/model/");

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_VERSION);
    let allOk = true;
    // Add one by one so a missing model file (not trained yet) doesn't break install
    for (const asset of ASSETS) {
      try {
        const res = await fetch(asset, { cache: "reload" });
        if (res.ok) await cache.put(asset, res);
        else allOk = false;
      } catch { allOk = false; }
    }
    self.skipWaiting();
    const clients = await self.clients.matchAll({ includeUncontrolled: true });
    clients.forEach((c) => c.postMessage({ type: "cached", ok: allOk }));
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== CACHE_VERSION).map((k) => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) return;

  event.respondWith(handle(req, url));
});

// Adds the headers that make the page "cross-origin isolated", which allows multi-threaded WebAssembly.
function withIsolation(res) {
  if (!res || res.status === 0 || res.type === "opaque" || res.type === "opaqueredirect") return res;
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

function handle(req, url) {
  return (async () => {
    const res = await respond(req, url);
    return withIsolation(res);
  })();
}

function respond(req, url) {
  return (async () => {
    const cache = await caches.open(CACHE_VERSION);
    const cached = await cache.match(req, { ignoreSearch: true });

    // labels.json is tiny and must always match the model: try the network first, cache only as the offline fallback
    if (url.pathname.endsWith("/model/labels.json")) {
      try {
        const res = await fetch(req, { cache: "no-store" });
        if (res.ok) { cache.put(req, res.clone()); return res; }
      } catch {}
      if (cached) return cached;
    }

    if (cached && HEAVY(url)) return cached;

    const network = fetch(req).then((res) => {
      if (res.ok) cache.put(req, res.clone());
      return res;
    });

    if (cached) {
      network.catch(() => {}); // refresh in background, ignore offline errors
      return cached;
    }
    try {
      return await network;
    } catch {
      if (req.mode === "navigate") {
        const shell = await cache.match("index.html");
        if (shell) return shell;
      }
      return new Response("Offline", { status: 503, statusText: "Offline" });
    }
  })();
}
