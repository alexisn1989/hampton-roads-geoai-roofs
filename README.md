# hampton-roads-geoai-roofs

**Segment Anything + USGS 3DEP 2024 LiDAR roof analysis for Larchmont, Norfolk, VA.**

Roofs (and, with text prompts, driveways, pools and trees) are segmented in 1 ft leaf-off
orthoimagery with Segment Anything, fused with a LiDAR nDSM, and every parcel is scored for:

* **tree canopy overhang** on roofs, two ways: *leaf-off structural* (LiDAR) and *leaf-on canopy cover* (NAIP NDVI)
* **possible unpermitted additions**: AI roof minus the official footprint, height-checked, tiered by permits
* **impervious surface ratio**

Everything is validated against hand-digitized ground truth (stratified 50-parcel sample) and
shown in a MapLibre viewer with a leaf-off / leaf-on / nDSM swipe.

![viewer](docs/viewer.gif)

## Architecture

```mermaid
flowchart LR
  subgraph sources[Public sources, no keys]
    VGIN[VGIN VBMP 2025<br/>1 ft leaf-off]
    NAIP[NAIP 2023<br/>4-band leaf-on]
    TNM[3DEP 2024 LiDAR<br/>VA_HamptonRoads_1_B23]
    HRG[HRGeo footprints]
    NOR[Norfolk parcels,<br/>permits, assessment]
  end
  subgraph nb01[01 fetch]
    F[fetch.py<br/>ArcGIS export/query, TNM, EPT, Socrata<br/>retry + cache]
  end
  subgraph nb02[02 LiDAR]
    L[lidar.py<br/>DSM / DTM / nDSM / multi-return<br/>3 ft, nested in 1 ft grid]
  end
  subgraph nb03[03 SAM: Colab GPU]
    S[segment.py + vectorize.py<br/>LangSAM text + box prompts<br/>1024 px tiles, 256 overlap, NMS]
  end
  subgraph nb04[04 fusion + eval]
    U[fusion.py<br/>overhang, footprint delta,<br/>impervious]
    E[evaluate.py<br/>IoU, P/R/F1, strata]
    R[report.py<br/>README table, web layers]
  end
  VGIN & NAIP & HRG & NOR --> F
  TNM --> F --> L
  F --> S
  L -- LiDAR seed boxes --> S
  S --> U
  L --> U
  F --> U
  U --> E --> R
  GT[(groundtruth/<br/>template.gpkg)] --> E
  R --> W[web/ MapLibre viewer]
```

All geometry and rasters are **EPSG:2284 (NAD83 / Virginia South, US survey feet)**:
imagery-aligned rasters on a 1 ft grid, LiDAR products on a 3 ft grid that nests exactly in it
(same origin, snapped to 12 ft), thresholds in ft / sqft. `aoi.py` holds the CRS and grid;
a test asserts every written raster lies on that lattice and areas come back in sqft. Only NAIP
(server-side) and the LiDAR points (from the LAZ header CRS) are reprojected, once.

## Data actually used

<!-- DATA:BEGIN -->
| Layer | Source actually used | Date |
|---|---|---|
| LiDAR | USGS 3DEP **`VA_HamptonRoads_B23` / `VA_HamptonRoads_1_B23`** (the 2024 Hampton Roads collection; TNM publishes it under this name), 14 LAZ tiles, 751 MB, NAD83(2011) / VA South ftUS (EPSG:6595) + NAVD88 | **flown 2024-02-19** (from the points' GPS time; every point in the AOI is from that day). Tiles published on TNM 2026-03-17 |
| Leaf-off imagery | VGIN VBMP 2025 true colour `VBMP2025_WGS`, exported at 1 ft into EPSG:2284 | **Spring 2025** (VGIN gives the season only; `2025-03-01` is a stand-in used solely to order imagery after the LiDAR) |
| Leaf-off colour-infrared | VGIN VBMP 2025 `VBMP2025_Infrared_WGS` (NIR, R, G), 1 ft | Spring 2025 |
| Leaf-on imagery | USGS NAIP ImageServer, scene `m_3607606_se_18_060_20231009`, 4-band, 0.6 m, exported at 2 ft | **2023-10-09** (newest NAIP over Larchmont) |
| Footprints | HRGeo `regionalgis/BuildingFootprintsFloodCalc/MapServer/0` (3,369 in the AOI bbox) | layer metadata `CreaDate` **2025-02-11** (used as the permit-window start; the capture date of the shapes is not published and is evidently older, see spot-check) |
| Parcels | Norfolk `OpenData/Parcels/MapServer/1`, 2,061 with their interior point in the AOI | current |
| Permits | data.norfolk.gov `fahm-yuh4`, 4,280 in the AOI box, whitelisted columns | 2016-04 → 2026-12-03 |
| Address / use / year built | FY2027 assessment roll `qva7-tzrf`, whitelisted columns (owner, grantor, grantee and legal description are never requested; `socrata()` refuses them) | FY2027 |
| AOI | Norfolk civic-league polygon **"Larchmont and Edgewater"** (name + geometry only), 3.84 km² incl. water | current |

Source probe (all reachable from the build environment): VGIN, TNM API + rockyweb, USGS
NAIP, HRGeo, Norfolk GIS and Socrata, dl.fbaipublicfiles.com. Two fallbacks were needed:
* USGS **rockyweb** serves one connection per client at ~120 KB/s and returns HTTP 429 for a second
  one, so `fetch.download` is sequential and resumable (HTTP Range); 2024 LAZ is not on the
  `prd-tnm` S3 bucket and has no EPT, so there is no faster mirror.
* **Hugging Face** large files redirect to `us.aws.cdn.hf.co`, which the build environment's
  network policy blocks, so GroundingDINO / BERT weights (LangSAM text prompts) could not be
  downloaded here. The CPU runs use plain SAM with box prompts and Meta's `sam_vit_b_01ec64.pth`
  from dl.fbaipublicfiles.com (SHA-256 `ec2df627…`). **The LangSAM text-prompt path was not
  executed in this environment**; it is wired up for Colab in notebook 03.
<!-- DATA:END -->

## Results (Larchmont run)

<!-- RESULTS:BEGIN -->
Executed end to end on real data: notebooks 01, 02, 04 (full AOI) and 03 (CPU smoke run,
2 seam-sharing tiles, 23.8 s/tile, 327 roof polygons). The full-AOI roofs used by notebook 04
come from `scripts/run_sam_cpu_boxes.py` (SAM vit_b, CPU, box prompts only: 3,369 footprints +
617 LiDAR seeds, 90 tiles in 19 min → 4,071 polygons, 3,604 roofs in the AOI). Numbers below
are from `outputs/summary.json`. **They will change when the Colab LangSAM (vit_h, text + box
prompts) output replaces the CPU box-only run**, and none is validated until ground truth exists.

| | |
|---|---|
| LiDAR | 71.75 M points gridded at 3 ft; 160 isolated spikes removed; NaN-only fill |
| LiDAR roof baseline | 2,799 roofs (nDSM ≥ 6 ft, multi-return ≤ 0.25, roughness ≤ 8 ft); the delivery has **no class 6 or 3-5** |
| Roofs with ≥ 25% overhang | **944** leaf-off structural (LiDAR) · **1,855** leaf-on canopy cover (NAIP NDVI) |
| Footprint-delta flags, residential parcels (attached to a footprint = possible addition) | 551 *no permit on record* · 48 *permit found* · 914 *height unverified* |
| Footprint-delta flags, residential (structure not in the footprint layer) | 61 no permit · 5 permit found · 16 height unverified |
| Non-residential delta pieces (set aside in a local CSV) | 271 |
| Impervious ratio, median parcel | 0.35 (SAM roofs only: the box-only run has no driveways/pools) · 0.34 NDVI baseline |

**Per-parcel candidate lists are produced locally and intentionally not published.** Notebook 04
writes `outputs/possible_additions.csv` (parcel ID, address, kind, tier, area, heights, permit
numbers, year built; never owner information) and `outputs/footprint_delta_nonresidential.csv`
to your machine only; both are gitignored. Everything committed (this README, the notebooks'
saved outputs, the spot-check figures and the viewer's `web/data` layers) refers to flags by an
anonymous flag ID and carries no address, parcel ID or permit number. Note that the viewer's
flag outlines and the spot-check image chips still show *where* each flag is. A flag is a
place to look, not a finding that anything is unpermitted.

![LiDAR products](docs/lidar_products.png)
<!-- RESULTS:END -->

## Metrics

Generated by `notebooks/04_fusion_and_eval.ipynb` from `outputs/metrics.json`; never hand-edited.

<!-- METRICS:BEGIN -->
**Status: pending ground truth.** The 50 stratified parcels in `groundtruth/template.gpkg` have not been digitized yet, so no accuracy numbers are reported. Rerun notebook 04 after labelling to fill this table.
<!-- METRICS:END -->

## Spot-check of flagged parcels

<!-- SPOT:BEGIN -->
Visual check on VBMP 2025 of the flags in `docs/spotcheck_random.png` (seeded random sample)
and `docs/spotcheck.png` (largest of each kind), all with a verified height. "Plausible" means the
imagery is consistent with a real roofed structure absent from the footprint. It does **not**
mean unpermitted: many permits are filed under other parcels or predate the window, and permit
types are coarse.

**Random sample of 10 verified flags (seed 7), the honest picture:**

| Flag | Kind | Verdict |
|---|---|---|
| #1549 | not in footprints | plausible: roofed building at the end of the driveway, no footprint |
| #1561 | not in footprints | **false positive**: tree canopy (leaf-off NDVI 0.38, just under the 0.41 veto) |
| #1303 | attached | **false positive**: strip along the roof edge (roof lean / footprint offset) |
| #1014 | attached | plausible: rear extension past the footprint |
| #1558 | not in footprints | uncertain: dark square in the yard, outbuilding or evergreen |
| #1106 | attached | uncertain: rear of house under canopy |
| #1477 | attached, permit found | uncertain: dark area between buildings (shadow?) |
| #1593 | not in footprints, permit found | plausible: new white-roofed accessory building |
| #1555 | not in footprints | **false positive**: trees beside a large building |
| #1030 | attached | **false positive**: narrow strip along the side of the house |

→ 3 plausible, 3 uncertain, **4 false positives**. Precision of the verified tiers is roughly
30-60% on this sample. The "height unverified" tier was not spot-checked as a whole and is
expected to be noisier (SAM spill onto low surfaces).

**Largest 5 of each kind:** all 5 *not in footprint layer* are whole houses missing from the
HRGeo layer (flags #1530, #1531, #1532, #1533 and #1591; built 1991-2023 per the assessment roll,
one with a permit on record), so the footprint layer has gaps, not just staleness. Of the 5 largest
*attached*: #1466 is a recent rebuild with a permit on record (the footprint shows the old house),
#915 and #918 show roofs that differ from their footprints (plausible), #916 is a **false
positive** (dark tree/shadow, 8.5 ft) and #917 is a **false positive** (roof lean along a
townhouse row).

Failure modes, in order of frequency: tree canopy (evergreen crowns pass the LiDAR tests;
the leaf-off NDVI veto only catches the greenest), roof-lean / registration strips along long
or tall buildings, and lawn or shrub spill from box-prompted SAM. The first full SAM run (no mask
clipping, 2 ft opening, no NDVI veto, all parcels) gave 1,917 flags whose largest examples were
SAM spill onto yards and parking lots and roof lean on ODU / apartment buildings. Each later
change (mask clipping, 4 ft opening, residential filter, LiDAR seed prompts, the attached /
not-in-layer split, the NDVI veto) was made after looking at imagery. The NDVI threshold was set
label-free (90th percentile of per-footprint leaf-off NDVI) rather than tuned to these verdicts.
<!-- SPOT:END -->

## Running it

```bash
pip install -e ".[lidar,notebooks,dev]"     # core + laspy/lazrs + jupyter
jupyter nbconvert --execute --inplace notebooks/01_fetch_imagery_lidar.ipynb   # ~2 h first time: rockyweb LAZ at ~120 KB/s
jupyter nbconvert --execute --inplace notebooks/02_lidar_ndsm.ipynb            # ~2 min
# 03: open in Colab with a GPU (see below), or CPU box-prompt fallback:
pip install -e ".[sam]" && python scripts/run_sam_cpu_boxes.py                 # ~20 min on 4 cores
jupyter nbconvert --execute --inplace notebooks/04_fusion_and_eval.ipynb       # ~1 min
pytest && ruff check .
```

**Notebook 03 on Colab (your part).** Upload/open `notebooks/03_samgeo_segmentation.ipynb` in
Colab, *Runtime → Change runtime type → GPU*, add a GitHub token as the Colab secret
`GITHUB_TOKEN` (the repo is private), run all. On GPU it picks `BACKEND="langsam"`, `vit_h`, all
90 tiles, checkpointing each tile to `data/sam/tiles/` so a disconnect resumes. The last cell
downloads `data/sam/sam_polygons.parquet`: put it in your local `data/sam/` and rerun notebook 04,
which prefers it over the CPU box-prompt output and records the choice in `outputs/summary.json`.

**Ground truth (your part).** Follow [`groundtruth/HOWTO.md`](groundtruth/HOWTO.md) to digitize
the 50 stratified parcels in QGIS, then rerun notebook 04: the metrics table above is regenerated.

**Viewer.** `python -m http.server -d web 8000` and open http://localhost:8000. Left of the
swipe is VBMP 2025 leaf-off (live VGIN tiles); the right side switches between NAIP 2023
colour-infrared, the LiDAR nDSM and VBMP. Overlays: footprints, AI roofs shaded by overhang
(toggle leaf-off / leaf-on), flags by tier, parcel impervious ratio. Automated check:
`NODE_PATH=$(npm root -g) node scripts/viewer_check.js && python scripts/make_gif.py`.

**Old LiDAR.** `fetch.select_lidar_tiles` raises unless the 2024 `VA_HamptonRoads_B23` tiles
match. Set `ALLOW_OLD_LIDAR = True` in notebook 01 (the `--allow-old-lidar` switch) to fall back
to `Norfolk_VA_LiDAR/VA_Norfolk_2013` or the 2011 FEMA Southern Cities EPT; the label is
written into the manifest and every output.

## Repository layout

```
notebooks/   01 fetch · 02 LiDAR nDSM · 03 SAM (Colab) · 04 fusion + eval   (executed copies)
src/hrroofs/ aoi · fetch · lidar · segment · vectorize · fusion · evaluate · report
groundtruth/ template.gpkg (50 stratified parcels + empty roof/impervious/overhang) · HOWTO.md
web/         MapLibre viewer + small GeoJSON / PNG layers in web/data
outputs/     summary.json · metrics.json · lidar_seed_prompts.geojson  (candidate CSVs: local only)
scripts/     run_sam_cpu_boxes.py · viewer_check.js · make_gif.py
pipelines/   ndsm_pdal.json (optional PDAL equivalent of lidar.py)
tests/       synthetic pytest suite (no network, no GPU)
data/        gitignored cache (imagery, LAZ, rasters, SAM output)
```

## Limits and caveats

<!-- LIMITS:BEGIN -->
* **Leaf-off vs leaf-on.** The LiDAR (Feb 2024) and VBMP imagery (spring 2025) are leaf-off,
  so *leaf-off structural overhang* measures branches above the roof (CHM > roof height + 1 ft
  with a high multi-return share). *Leaf-on canopy cover* is the share of roof pixels with NAIP
  Oct 2023 NDVI ≥ 0.20, i.e. what a summer view shows. They answer different questions; NAIP
  is also 2 ft, older, and not co-registered with the footprints as tightly as VBMP.
* **No LangSAM tree mask yet.** Without the Colab text-prompt run, leaf-off overhang uses the
  LiDAR rule alone (`tree_mask_used = false` in the roof table), and impervious counts roofs
  only (no driveways / pools).
* **Box prompts only on CPU.** SAM can only find what it is prompted for: footprints plus LiDAR
  seed pieces. Structures that are neither in the footprint layer nor elevated / single-return
  in the Feb 2024 LiDAR are invisible to this run. Masks are clipped to their (4 ft padded) box.
* **LiDAR classification.** The 2024 delivery is classified 1 / 2 / 7 / 18 only; there is no
  building or vegetation class, so the "class 6" baseline is an nDSM + multi-return + roughness
  rule and vegetation is the multi-return share. Noise points (7/18) are also flagged withheld.
* **Roof lean.** VBMP is not a true ortho: tall or long buildings lean several feet off their
  footprints. A 4 ft opening removes strips < 8 ft wide, and non-residential and condominium
  parcels are set aside, but lean strips on two-storey houses still appear.
* **Height unverified.** The imagery is ~1 year newer than the LiDAR, so pieces that are low in
  the LiDAR (and not vegetation there) are kept as *height unverified*, as the plan requires.
  Most are SAM spill onto patios, lawns and driveways; treat this tier as low confidence.
* **Footprint layer date.** HRGeo publishes no capture date; the layer's metadata creation date
  (2025-02-11) opens the permit window. Houses built in 1991-2023 are missing from it, so
  "not in footprint layer" says more about the layer than about the owners.
* **Permits** are matched by parcel ID (GPIN) only (Building and Zoning types, excluding reroof/solar,
  demolition, homestay), on or after the footprint layer date.
* **CRS.** EPSG:6595 (NAD83(2011)) to EPSG:2284 (NAD83) is a null datum shift in PROJ here;
  sub-metre datum differences are ignored.
* **AOI** is the civic league "Larchmont and Edgewater" (3.84 km² incl. the Lafayette River),
  not Larchmont alone.
* **CIR NDVI** is computed from VGIN's display-stretched 8-bit tiles, so it is relative, not
  radiometric. The veto threshold is set per run from the data.
* **No accuracy numbers yet.** The metrics table stays "pending ground truth" until the 50
  parcels are digitized; nothing in this README is a validated accuracy.
* **Viewer CDN.** `web/` loads MapLibre GL 4.7.1 from unpkg and VBMP tiles live from VGIN.
  The build container could not reach unpkg, so `scripts/viewer_check.js` can serve the
  identical npm package locally (`MAPLIBRE_DIST`).
<!-- LIMITS:END -->
