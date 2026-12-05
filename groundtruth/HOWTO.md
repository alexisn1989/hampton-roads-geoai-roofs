# Digitizing ground truth in QGIS

`template.gpkg` holds a **stratified random sample of 50 residential parcels** in
Larchmont (EPSG:2284, US survey feet) and three empty layers for you to draw in.
Notebook 04 builds it once and never overwrites it.

| Layer | Contents | Draw |
|---|---|---|
| `parcels` | the 50 parcels; `stratum`, `seed`, `gt_id`, `stratum_population`, `label_status` | nothing (edit `label_status` only) |
| `roof` | empty | one polygon **per building roof** in each parcel, at the roof edge (eaves), including garages, sheds and additions ≥ ~50 sqft |
| `impervious` | empty, field `kind` | driveways, walks, patios, pools, sport courts (`kind` = `driveway` / `patio` / `pool` / `other`); do **not** redraw roofs, evaluation adds them |
| `overhang` | empty | the part of each roof covered by tree canopy as seen in the leaf-off VBMP 2025 image |

Strata (seed `20250211`; targets 20 / 15 / 15):

* `high_mismatch`: LiDAR-roof vs HRGeo footprint symmetric difference ≥ 80th percentile
* `heavy_vegetation`: canopy fraction (nDSM > 10 ft and multi-return ≥ 0.3) ≥ 75th percentile
* `clean_baseline`: both at or below the median

Metrics are reported per stratum and stratum-weighted by each stratum's share of eligible
parcels (`stratum_population`), so the oversampled hard cases do not skew the overall number.

## Steps

1. Open QGIS (3.28+), drag in `groundtruth/template.gpkg` (all four layers).
2. Background imagery: *Layer → Add Layer → Add ArcGIS REST Server Layer…*, new connection
   `https://vginmaps.vdem.virginia.gov/arcgis/rest/services/VBMP_Imagery/VBMP2025_WGS/MapServer`
   (or add `data/raw/vgin_VBMP2025_WGS_1ft.tif` if you ran notebook 01). Optionally add
   `data/lidar/ndsm_3ft.tif` with a pseudocolour ramp; heights help at the eaves.
3. Set the project CRS to **EPSG:2284**. *Settings → Options → Digitizing*: enable snapping
   to the active layer (vertex + segment, 6 px) and leave *Avoid overlap* off.
4. Style `parcels` with no fill and a thick outline, and label it with `gt_id`.
   Zoom to one parcel at a time (attribute table → *Zoom to selected*).
5. Select the `roof` layer, toggle editing, *Add Polygon Feature*. Set `gt_id` to the parcel's
   `gt_id`. Trace the outer roof edge, not the wall line; one feature per building.
   For rectilinear roofs, *Processing Toolbox → Orthogonalize* can square the corners afterwards.
6. Same for `impervious` (set `kind`) and `overhang` (canopy over roof only; clip to the roof).
7. In `parcels`, set `label_status` to `done` (or `skip` with a reason in a note) per parcel.
8. Save edits (`Ctrl+S`). Rerun notebook 04: the README metrics table is regenerated from
   `outputs/metrics.json`.

Tips: label every building on a parcel, including detached garages that straddle the line
(draw the whole roof; evaluation uses parcels to pick buildings by their interior point).
Where you cannot tell roof from canopy, draw your best guess and add a `note`.
