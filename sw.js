const CACHE_NAME = "chess-analyzer-v1";
const APP_SHELL = [
  "./",
  "./index.html",
  "./style.css",
  "./app.js",
  "./pieces.svg",
  "./manifest.webmanifest",
  "./app-icon.svg",
  "./vendor/stockfish/stockfish-19-lite-single.js",
  "./vendor/stockfish/stockfish-19-lite-single.wasm",
];
const APP_SHELL_PATHS = new Set(
  APP_SHELL.map((asset) => new URL(asset, self.registration.scope).pathname),
);

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((names) => Promise.all(
        names
          .filter((name) => name.startsWith("chess-analyzer-") && name !== CACHE_NAME)
          .map((name) => caches.delete(name)),
      ))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin) return;

  const isNavigation = request.mode === "navigate";
  if (!isNavigation && !APP_SHELL_PATHS.has(url.pathname)) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    try {
      const response = await fetch(request);
      if (response.ok && APP_SHELL_PATHS.has(url.pathname)) {
        await cache.put(request, response.clone());
      }
      if (isNavigation && !response.ok) {
        return await cache.match("./index.html") || response;
      }
      return response;
    } catch (error) {
      const cachedResponse = await cache.match(request);
      if (cachedResponse) return cachedResponse;
      if (isNavigation) {
        const appShell = await cache.match("./index.html");
        if (appShell) return appShell;
      }
      throw error;
    }
  })());
});
