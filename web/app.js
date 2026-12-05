/* Larchmont roof viewer: two synced MapLibre maps with a swipe divider. */
const VGIN = "https://vginmaps.vdem.virginia.gov/arcgis/rest/services/VBMP_Imagery/VBMP2025_WGS/MapServer/tile/{z}/{y}/{x}";
const CENTER = [-76.3051, 36.8955];

function baseStyle() {
  return {
    version: 8,
    sources: {
      vgin: { type: "raster", tiles: [VGIN], tileSize: 256, maxzoom: 20,
              attribution: "Imagery: VGIN VBMP 2025 · NAIP 2023 USDA/USGS · LiDAR: USGS 3DEP" },
    },
    layers: [{ id: "vgin", type: "raster", source: "vgin" }],
  };
}

const left = new maplibregl.Map({ container: "map-left", style: baseStyle(), center: CENTER, zoom: 15.2, maxZoom: 21 });
const right = new maplibregl.Map({ container: "map-right", style: baseStyle(), center: CENTER, zoom: 15.2, maxZoom: 21,
                                   attributionControl: false });
left.addControl(new maplibregl.NavigationControl(), "bottom-left");
left.addControl(new maplibregl.ScaleControl({ unit: "imperial" }), "bottom-left");

// --- keep the two cameras in sync
let syncing = false;
function sync(src, dst) {
  src.on("move", () => {
    if (syncing) return;
    syncing = true;
    dst.jumpTo({ center: src.getCenter(), zoom: src.getZoom(), bearing: src.getBearing(), pitch: src.getPitch() });
    syncing = false;
  });
}
sync(left, right);
sync(right, left);

// --- swipe divider
const swipe = document.getElementById("swipe");
const mapsEl = document.getElementById("maps");
function setSwipe(frac) {
  frac = Math.min(0.98, Math.max(0.02, frac));
  swipe.style.left = `${frac * 100}%`;
  swipe.setAttribute("aria-valuenow", Math.round(frac * 100));
  document.getElementById("map-right").style.clipPath = `inset(0 0 0 ${frac * 100}%)`;
}
let dragging = false;
swipe.addEventListener("pointerdown", (e) => { dragging = true; swipe.setPointerCapture(e.pointerId); });
swipe.addEventListener("pointerup", () => { dragging = false; });
swipe.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  const r = mapsEl.getBoundingClientRect();
  setSwipe((e.clientX - r.left) / r.width);
});
swipe.addEventListener("keydown", (e) => {
  const cur = parseFloat(swipe.style.left || "50") / 100;
  if (e.key === "ArrowLeft") setSwipe(cur - 0.05);
  if (e.key === "ArrowRight") setSwipe(cur + 0.05);
});
window.setSwipe = setSwipe; // used by the screenshot / GIF script
window.__maps = [left, right];

// --- overlay layers (added to both maps)
const ohField = () => document.querySelector('input[name="oh"]:checked').value;

function roofPaint() {
  return {
    "fill-color": ["interpolate", ["linear"], ["coalesce", ["get", ohField()], 0],
                   0, "rgba(255,77,77,0.05)", 25, "rgba(255,140,0,0.45)", 60, "rgba(0,200,80,0.75)"],
    "fill-outline-color": "#ff4d4d",
  };
}

async function addOverlays(map, layers) {
  const add = (id, url) => map.addSource(id, { type: "geojson", data: url });
  add("parcels", "data/parcels.geojson");
  add("footprints", "data/footprints.geojson");
  add("roofs", "data/roofs.geojson");
  add("flags", "data/flags.geojson");
  add("aoi", "data/aoi.geojson");
  map.addSource("ndsm", { type: "image", url: layers.ndsm.url, coordinates: layers.ndsm.coordinates });
  map.addSource("naip", { type: "image", url: layers.naip.url, coordinates: layers.naip.coordinates });
  map.addLayer({ id: "naip", type: "raster", source: "naip", layout: { visibility: "none" } });
  map.addLayer({ id: "ndsm", type: "raster", source: "ndsm", layout: { visibility: "none" }, paint: { "raster-opacity": 0.9 } });
  map.addLayer({ id: "parcels", type: "fill", source: "parcels", layout: { visibility: "none" }, paint: {
    "fill-color": ["interpolate", ["linear"], ["coalesce", ["get", "impervious_ratio"], 0],
                   0, "#2c7bb6", 0.3, "#ffffbf", 0.6, "#d7191c"],
    "fill-opacity": 0.55, "fill-outline-color": "#ffffff" } });
  map.addLayer({ id: "footprints", type: "line", source: "footprints", paint: { "line-color": "#ffd400", "line-width": 1 } });
  map.addLayer({ id: "roofs", type: "fill", source: "roofs", paint: roofPaint() });
  const tierColor = ["match", ["get", "tier"], "no permit on record", "#ff00ff", "permit found", "#00e5ff", "#ffffff"];
  map.addLayer({ id: "flags", type: "line", source: "flags", filter: ["!=", ["get", "tier"], "height unverified"],
                 paint: { "line-color": tierColor, "line-width": 2.5 } });
  // dasharray cannot be data-driven, so "height unverified" gets its own dashed layer
  map.addLayer({ id: "flags-unverified", type: "line", source: "flags", filter: ["==", ["get", "tier"], "height unverified"],
                 paint: { "line-color": "#ffffff", "line-width": 2, "line-dasharray": [2, 1.5] } });
  map.addLayer({ id: "flags-fill", type: "fill", source: "flags", paint: { "fill-color": "#ff00ff", "fill-opacity": 0.15 } });
  map.addLayer({ id: "aoi", type: "line", source: "aoi", paint: { "line-color": "#ff9900", "line-width": 2 } });
}

function setVisible(map, id, on) {
  if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", on ? "visible" : "none");
}

function applyRight() {
  const v = document.querySelector('input[name="right"]:checked').value;
  setVisible(right, "naip", v === "naip");
  setVisible(right, "ndsm", v === "ndsm");
  document.getElementById("label-right").textContent =
    { naip: "NAIP 2023 · leaf-on (CIR)", ndsm: "LiDAR nDSM · Feb 2024 (0–80 ft)", vgin: "VBMP 2025 · leaf-off" }[v];
}

function applyOverlays() {
  document.querySelectorAll("input[data-layer]").forEach((cb) => {
    for (const m of [left, right]) {
      setVisible(m, cb.dataset.layer, cb.checked);
      if (cb.dataset.layer === "flags") for (const id of ["flags-fill", "flags-unverified"]) setVisible(m, id, cb.checked);
    }
  });
}

const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));

function popupHtml(layer, p) {
  if (layer === "flags") {
    const title = p.kind === "not in footprint layer" ? "Structure not in footprint layer" : "Possible addition";
    return `<b>${title} #${p.flag_id}</b><table>
      <tr><td>Address</td><td>${p.address ?? "–"}</td></tr><tr><td>GPIN</td><td>${p.GPIN}</td></tr>
      <tr><td>Kind</td><td>${p.kind}</td></tr><tr><td>Tier</td><td>${p.tier}</td></tr><tr><td>Area</td><td>${fmt(p.area_sqft, 0)} sqft</td></tr>
      <tr><td>Median nDSM</td><td>${fmt(p.ndsm_med_ft)} ft</td></tr><tr><td>Permits since footprints</td><td>${p.n_permits}</td></tr>
      <tr><td>Year built</td><td>${fmt(p.year_built, 0)}</td></tr></table><i>Candidate for review only.</i>`;
  }
  if (layer === "roofs") {
    return `<b>Roof</b><table><tr><td>Source</td><td>${p.source}</td></tr>
      <tr><td>Roof height</td><td>${fmt(p.roof_ht_ft)} ft</td></tr>
      <tr><td>Overhang leaf-off</td><td>${fmt(p.overhang_leafoff_pct)}%</td></tr>
      <tr><td>Canopy cover leaf-on</td><td>${fmt(p.overhang_leafon_pct)}%</td></tr></table>`;
  }
  return `<b>Parcel ${p.GPIN}</b><table>
    <tr><td>Impervious (AI)</td><td>${fmt(100 * p.impervious_ratio)}%</td></tr>
    <tr><td>Non-veg (NDVI baseline)</td><td>${fmt(100 * p.impervious_ratio_ndvi)}%</td></tr>
    <tr><td>Pool</td><td>${fmt(p.pool_sqft, 0)} sqft</td></tr>
    <tr><td>Overhang leaf-off / on</td><td>${fmt(p.overhang_leafoff_pct)}% / ${fmt(p.overhang_leafon_pct)}%</td></tr></table>`;
}

function wirePopups(map) {
  for (const id of ["flags-fill", "roofs", "parcels"]) {
    map.on("click", id, (e) => {
      const f = e.features[0];
      new maplibregl.Popup().setLngLat(e.lngLat).setHTML(popupHtml(id === "flags-fill" ? "flags" : id, f.properties)).addTo(map);
      e.preventDefault();
    });
    map.on("mouseenter", id, () => { map.getCanvas().style.cursor = "pointer"; });
    map.on("mouseleave", id, () => { map.getCanvas().style.cursor = ""; });
  }
}

function showSummary(s) {
  const dl = document.querySelector("#summary dl");
  const rows = [
    ["Roofs from", s.roof_source],
    ["LiDAR", `${s.lidar.split(" ")[0]} · ${s.lidar_acquired[0]}`],
    ["Leaf-off", s.imagery_leafoff],
    ["Leaf-on", s.imagery_leafon.join(", ")],
    ["Footprints", `HRGeo layer ${s.footprint_layer_date}`],
    ["Roofs", s.n_roofs.toLocaleString()],
    ["≥25% overhang", `${s.overhang_roofs_ge25_leafoff} leaf-off · ${s.overhang_roofs_ge25_leafon} leaf-on`],
    ["Possible additions", Object.entries(s.possible_additions).map(([k, v]) => `${v} ${k}`).join(" · ")],
    ["Not in footprints", Object.entries(s.structures_not_in_footprint_layer).map(([k, v]) => `${v} ${k}`).join(" · ")],
    ["Metrics", s.metrics_status],
  ];
  dl.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

(async () => {
  const layers = await (await fetch("data/layers.json")).json();
  showSummary(layers.summary);
  const ready = (m) => new Promise((res) => (m.loaded() ? res() : m.on("load", res)));
  await Promise.all([ready(left), ready(right)]);
  await addOverlays(left, layers);
  await addOverlays(right, layers);
  wirePopups(left);
  wirePopups(right);
  applyRight();
  applyOverlays();
  document.querySelectorAll('input[name="right"]').forEach((r) => r.addEventListener("change", applyRight));
  document.querySelectorAll("input[data-layer]").forEach((c) => c.addEventListener("change", applyOverlays));
  document.querySelectorAll('input[name="oh"]').forEach((r) => r.addEventListener("change", () => {
    for (const m of [left, right]) m.setPaintProperty("roofs", "fill-color", roofPaint()["fill-color"]);
  }));
  window.viewerReady = true;
})();
