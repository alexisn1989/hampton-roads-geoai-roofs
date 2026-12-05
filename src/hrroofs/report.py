"""README metrics table, run manifest and web-viewer exports."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .evaluate import PENDING

BEGIN = "<!-- METRICS:BEGIN -->"
END = "<!-- METRICS:END -->"
METHOD_NAMES = {
    "sam": "SAM / LangSAM roofs",
    "hrgeo_footprint": "HRGeo footprint (as-is)",
    "lidar_class6": "LiDAR class 6 / nDSM baseline",
}


def _f(v, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def metrics_markdown(results: dict) -> str:
    """Markdown generated only from evaluate() output — never placeholder numbers."""
    if not results or results.get("status") != "ok":
        return (f"**Status: {PENDING}.** The 50 stratified parcels in "
                "`groundtruth/template.gpkg` have not been digitized yet, so no accuracy "
                "numbers are reported. Rerun notebook 04 after labelling to fill this table.")
    lines = [
        f"Labelled parcels: {results['n_parcels_labelled']}. Building match at IoU ≥ 0.5. "
        "Weighted = stratum-weighted by each stratum's share of eligible AOI parcels.",
        "",
        "| Method | Precision | Recall | F1 | Mean best IoU | Weighted F1 |",
        "|---|---|---|---|---|---|",
    ]
    for m, r in results["methods"].items():
        o = r["overall"]
        lines.append(f"| {METHOD_NAMES.get(m, m)} | {_f(o['precision'])} | {_f(o['recall'])} | "
                     f"{_f(o['f1'])} | {_f(o['mean_best_iou'])} | {_f(r['weighted']['f1'])} |")
    strata = sorted({s for r in results["methods"].values() for s in r["per_stratum"]})
    if strata:
        lines += ["", "Per-stratum F1:", "",
                  "| Method | " + " | ".join(strata) + " |", "|---|" + "---|" * len(strata)]
        for m, r in results["methods"].items():
            lines.append(f"| {METHOD_NAMES.get(m, m)} | " + " | ".join(
                _f(r["per_stratum"].get(s, {}).get("f1")) for s in strata) + " |")
    if "impervious" in results:
        c = results["impervious"]
        lines += ["", f"Impervious pixels (1 ft): precision {_f(c['precision'])}, recall "
                      f"{_f(c['recall'])}, IoU {_f(c['iou'])}; TP {c['tp']:,} / FP {c['fp']:,} / "
                      f"FN {c['fn']:,} / TN {c['tn']:,} sqft."]
    if "overhang" in results and results["overhang"].get("n"):
        o = results["overhang"]
        lines += ["", f"Leaf-off overhang on {o['n']} labelled roofs: MAE "
                      f"{o['mae_pct_pts']:.1f} pct-pts, bias {o['bias_pct_pts']:+.1f} pct-pts."]
    return "\n".join(lines)


def update_readme(readme: Path, block: str) -> bool:
    readme = Path(readme)
    text = readme.read_text()
    new = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), f"{BEGIN}\n{block}\n{END}", text,
                 flags=re.S)
    if new != text:
        readme.write_text(new)
        return True
    return False


def to_web_geojson(gdf, path, columns, precision: int = 7, simplify_ft: float = 0.0):
    """Write a small EPSG:4326 GeoJSON for the MapLibre viewer (display copy only:
    ``simplify_ft`` simplifies in EPSG:2284 feet before reprojecting)."""
    g = gdf[[c for c in columns if c in gdf] + ["geometry"]]
    if simplify_ft:
        g = g.assign(geometry=g.geometry.simplify(simplify_ft, preserve_topology=True))
    g = g.to_crs(4326)
    for c in g.columns:
        if c != "geometry" and g[c].dtype.kind == "f":
            g[c] = g[c].round(2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    g.to_file(path, driver="GeoJSON", COORDINATE_PRECISION=precision)
    return path


def colorize(arr, vmin, vmax, cmap: str = "viridis", alpha_mask=None):
    """Float raster -> RGBA uint8 (transparent where NaN / alpha_mask False)."""
    import matplotlib

    cm = matplotlib.colormaps[cmap]
    norm = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / (vmax - vmin), 0, 1)
    rgba = (cm(norm) * 255).astype(np.uint8)
    a = np.isfinite(arr)
    if alpha_mask is not None:
        a &= alpha_mask
    rgba[..., 3] = np.where(a, 255, 0)
    return rgba


def raster_corners_lonlat(grid):
    """MapLibre image-source corners [[tl],[tr],[br],[bl]] for a grid in EPSG:2284."""
    from pyproj import Transformer

    t = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    xmin, ymin, xmax, ymax = grid.bounds
    pts = [(xmin, ymax), (xmax, ymax), (xmax, ymin), (xmin, ymin)]
    return [list(map(lambda v: round(v, 7), t.transform(*p))) for p in pts]


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return path
