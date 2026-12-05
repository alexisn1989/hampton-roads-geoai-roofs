// Serve web/ locally, load the viewer in headless Chromium, check layers and console
// errors, and write swipe frames for docs/viewer.gif (assembled by scripts/make_gif.py).
//
//   NODE_PATH=$(npm root -g) node scripts/viewer_check.js
//
// Exit code 1 on console/page errors, missing layers or empty GeoJSON.
const http = require("http");
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "..");
const WEB = path.join(ROOT, "web");
const OUT = path.join(WEB, ".screenshots");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
                ".geojson": "application/geo+json", ".png": "image/png", ".jpg": "image/jpeg" };

const server = http.createServer((req, res) => {
  const p = path.join(WEB, decodeURIComponent(req.url.split("?")[0]).replace(/^\/+/, "") || "index.html");
  if (!p.startsWith(WEB) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "content-type": TYPES[path.extname(p)] || "application/octet-stream" });
  fs.createReadStream(p).pipe(res);
});

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  await new Promise((r) => server.listen(8765, "127.0.0.1", r));
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 760 }, deviceScaleFactor: 1 });
  const errors = [], failed = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("requestfailed", (r) => failed.push(r.url()));
  // Where unpkg.com is unreachable (sandboxed CI), serve the identical npm package locally:
  //   npm pack maplibre-gl@4.7.1 && tar xzf maplibre-gl-4.7.1.tgz; MAPLIBRE_DIST=package/dist
  if (process.env.MAPLIBRE_DIST) {
    await page.route("https://unpkg.com/maplibre-gl@4.7.1/dist/**", (route) => {
      const f = path.join(process.env.MAPLIBRE_DIST, route.request().url().split("/dist/")[1]);
      route.fulfill({ path: f, contentType: TYPES[path.extname(f)] || "application/octet-stream" });
    });
  }
  await page.goto("http://127.0.0.1:8765/index.html");
  await page.waitForFunction("window.viewerReady === true", null, { timeout: 90000 }).catch((e) => {
    console.log(JSON.stringify({ errors, failed: failed.slice(0, 10) }, null, 2)); throw e; });
  const layers = await page.evaluate(() => {
    const ids = ["naip", "ndsm", "parcels", "footprints", "roofs", "flags", "flags-fill", "flags-unverified", "aoi"];
    return Object.fromEntries(ids.map((i) => [i, window.__maps.every((m) => !!m.getLayer(i))]));
  });
  const features = await page.evaluate(async () => {
    const out = {};
    for (const n of ["roofs", "flags", "parcels", "footprints"]) out[n] = (await (await fetch(`data/${n}.geojson`)).json()).features.length;
    return out;
  });
  await page.evaluate(() => window.__maps[0].jumpTo({ center: [-76.3048, 36.8957], zoom: 17.4 }));
  await page.waitForTimeout(6000);
  const frames = [];
  for (const [i, f] of [0.2, 0.35, 0.5, 0.65, 0.8, 0.65, 0.5, 0.35].entries()) {
    await page.evaluate((x) => window.setSwipe(x), f);
    await page.waitForTimeout(600);
    const p = path.join(OUT, `f${String(frames.length).padStart(2, "0")}_swipe${i}.png`);
    await page.screenshot({ path: p });
    frames.push(p);
  }
  await page.check('input[name="right"][value="ndsm"]');
  await page.evaluate(() => window.setSwipe(0.5));
  await page.waitForTimeout(2500);
  for (let k = 0; k < 3; k++) {
    const p = path.join(OUT, `f${String(frames.length).padStart(2, "0")}_ndsm.png`);
    await page.screenshot({ path: p });
    frames.push(p);
  }
  await page.check('input[data-layer="parcels"]');
  await page.waitForTimeout(1500);
  await page.screenshot({ path: path.join(OUT, "parcels.png") });
  // click a flag to check the popup
  const flagged = await page.evaluate(() => {
    const m = window.__maps[0];
    const f = m.queryRenderedFeatures({ layers: ["flags-fill"] });
    return f.length;
  });
  await browser.close();
  server.close();
  const report = { console_errors: errors, failed_requests: failed.slice(0, 20), layers, features, flags_rendered_in_view: flagged, frames: frames.length };
  console.log(JSON.stringify(report, null, 2));
  const bad = errors.length || Object.values(layers).some((v) => !v) || Object.values(features).some((n) => n === 0);
  process.exit(bad ? 1 : 0);
})().catch((e) => { console.error(e); server.close(); process.exit(1); });
