"""Validation against hand-digitized ground truth.

* per-building IoU and P/R/F1 at IoU >= 0.5 (greedy one-to-one matching)
* impervious pixel confusion matrix on the 1 ft grid, inside labelled parcels
* overhang % error per ground-truth roof
* per stratum and stratum-weighted (weights = stratum share of eligible AOI parcels)
* the stratified 50-parcel ground-truth template (seed and strata recorded)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .aoi import CRS, Grid, check_crs

IOU_MATCH = 0.5
STRATA = {"high_mismatch": 20, "heavy_vegetation": 15, "clean_baseline": 15}
GT_LAYERS = ("parcels", "roof", "impervious", "overhang")
PENDING = "pending ground truth"


# ------------------------------------------------------------------------ geometry IoU
def iou(a, b) -> float:
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_iou: float  # over matched pairs
    mean_best_iou: float  # over ground-truth buildings (0 when unmatched)

    def to_dict(self):
        return asdict(self)


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def match_polygons(pred, gt, thr: float = IOU_MATCH) -> MatchResult:
    """Greedy one-to-one matching by descending IoU."""
    from shapely import STRtree

    pg = list(pred.geometry) if hasattr(pred, "geometry") else list(pred)
    gg = list(gt.geometry) if hasattr(gt, "geometry") else list(gt)
    pairs = []
    if pg and gg:
        tree = STRtree(pg)
        for j, g in enumerate(gg):
            for i in tree.query(g):
                v = iou(pg[i], g)
                if v > 0:
                    pairs.append((v, int(i), j))
    pairs.sort(reverse=True)
    used_p, used_g, matched = set(), set(), []
    best = np.zeros(len(gg))
    for v, i, j in pairs:
        best[j] = max(best[j], v)
        if v >= thr and i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched.append(v)
    tp = len(matched)
    fp, fn = len(pg) - tp, len(gg) - tp
    p, r, f = prf(tp, fp, fn)
    return MatchResult(tp, fp, fn, p, r, f, float(np.mean(matched)) if matched else 0.0,
                       float(best.mean()) if len(gg) else 0.0)


# --------------------------------------------------------------------- pixel confusion
def pixel_confusion(pred_geoms, gt_geoms, region_geoms, res: float = 1.0) -> dict:
    """Confusion matrix of impervious vs not, counted on a ``res`` ft grid within the
    region (labelled parcels).  Counts are pixels == sqft at 1 ft."""
    from shapely.ops import unary_union

    from .fusion import rasterize_mask

    region = unary_union(list(region_geoms))
    if region.is_empty:
        return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    grid = Grid.from_bounds(region.bounds, res, snap=max(res, 1.0))
    inside = rasterize_mask([region], grid)
    p = rasterize_mask(list(pred_geoms), grid) & inside
    g = rasterize_mask(list(gt_geoms), grid) & inside
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((inside & ~p & ~g).sum())
    pr, rc, f1 = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc, "f1": f1,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "accuracy": (tp + tn) / (tp + fp + fn + tn) if inside.any() else 0.0,
            "pixel_sqft": res * res}


def overhang_error(pred_pct, gt_pct) -> dict:
    pred_pct, gt_pct = np.asarray(pred_pct, float), np.asarray(gt_pct, float)
    ok = np.isfinite(pred_pct) & np.isfinite(gt_pct)
    if not ok.any():
        return {"n": 0, "mae_pct_pts": np.nan, "bias_pct_pts": np.nan}
    e = pred_pct[ok] - gt_pct[ok]
    return {"n": int(ok.sum()), "mae_pct_pts": float(np.abs(e).mean()),
            "bias_pct_pts": float(e.mean())}


def gt_overhang_pct(gt_roofs, gt_overhang) -> np.ndarray:
    from shapely.ops import unary_union

    if gt_overhang is None or len(gt_overhang) == 0:
        return np.zeros(len(gt_roofs))
    oh = unary_union(list(gt_overhang.geometry))
    return np.array([100 * g.intersection(oh).area / g.area if g.area else np.nan
                     for g in gt_roofs.geometry])


# -------------------------------------------------------------------------- stratified
def stratum_weights(strata_population: dict) -> dict:
    tot = sum(strata_population.values())
    return {k: v / tot for k, v in strata_population.items()} if tot else {}


def weighted(per_stratum: dict, weights: dict, key: str) -> float:
    vals = [(weights[s], r[key]) for s, r in per_stratum.items()
            if s in weights and r.get(key) is not None and np.isfinite(r[key])]
    if not vals:
        return np.nan
    w = sum(v[0] for v in vals)
    return sum(a * b for a, b in vals) / w


def load_ground_truth(path):
    """Read the four GT layers; returns dict or None if no roof labels exist yet."""
    import geopandas as gpd
    import pyogrio

    layers = {name for name, _ in pyogrio.list_layers(path)}
    out = {}
    for name in GT_LAYERS:
        out[name] = gpd.read_file(path, layer=name) if name in layers else None
        if out[name] is not None and out[name].crs is None:
            out[name] = out[name].set_crs(CRS)
    if out["roof"] is None or len(out["roof"]) == 0:
        return None
    return out


def evaluate(gt: dict | None, predictions: dict, pred_overhang_on_gt=None,
             parcel_id: str = "GPIN") -> dict:
    """Evaluate predictions per stratum.

    ``predictions`` maps method name -> roof GeoDataFrame (e.g. 'sam', 'hrgeo_footprint',
    'lidar_class6'), plus optional 'impervious' -> GeoDataFrame.  ``pred_overhang_on_gt``
    is a callable(gt_roofs) -> leaf-off overhang % per GT roof (fusion applied to the
    labelled roofs, isolating the overhang rule from segmentation)."""
    if gt is None:
        return {"status": PENDING}
    parcels = gt["parcels"]
    check_crs(parcels)
    meta = json.loads(parcels.attrs.get("meta", "{}")) if hasattr(parcels, "attrs") else {}
    labelled = parcels[parcels[parcel_id].isin(_labelled_parcels(gt, parcels, parcel_id))]
    pop = {s: int(v) for s, v in json.loads(
        labelled["stratum_population"].iloc[0]).items()} if "stratum_population" in labelled and len(labelled) else {}
    weights = stratum_weights(pop) if pop else {}
    res = {"status": "ok", "n_parcels_labelled": int(len(labelled)), "weights": weights,
           "methods": {}, "meta": meta}
    for method, pred in predictions.items():
        if method == "impervious" or pred is None:
            continue
        per = {}
        for s, grp in labelled.groupby("stratum"):
            region = grp.union_all()
            g_r = gt["roof"][gt["roof"].intersects(region)]
            p_r = pred[pred.intersects(region)]
            p_r = p_r[p_r.geometry.representative_point().within(region)]
            g_r = g_r[g_r.geometry.representative_point().within(region)]
            per[s] = match_polygons(p_r, g_r).to_dict()
            per[s]["n_gt"] = int(len(g_r))
        allm = match_polygons(
            pred[pred.geometry.representative_point().within(labelled.union_all())],
            gt["roof"][gt["roof"].geometry.representative_point().within(labelled.union_all())])
        res["methods"][method] = {
            "overall": allm.to_dict(), "per_stratum": per,
            "weighted": {k: weighted(per, weights, k) for k in ("precision", "recall", "f1", "mean_best_iou")},
        }
    if predictions.get("impervious") is not None:
        # labellers draw driveways/patios/pools only; roofs are added from the roof layer
        gt_imp = list(gt["roof"].geometry)
        if gt.get("impervious") is not None:
            gt_imp += list(gt["impervious"].geometry)
        res["impervious"] = pixel_confusion(predictions["impervious"].geometry, gt_imp,
                                            labelled.geometry)
    if pred_overhang_on_gt is not None and gt.get("overhang") is not None:
        g_r = gt["roof"]
        res["overhang"] = overhang_error(pred_overhang_on_gt(g_r), gt_overhang_pct(g_r, gt["overhang"]))
    return res


def _labelled_parcels(gt, parcels, parcel_id):
    from shapely.ops import unary_union

    roofs = unary_union(list(gt["roof"].geometry))
    return parcels[parcels.intersects(roofs)][parcel_id].tolist()


# ------------------------------------------------------------------- template builder
def stratify_parcels(metrics: pd.DataFrame, mismatch_col="mismatch", veg_col="veg_frac",
                     mismatch_hi: float | None = None, veg_hi: float | None = None) -> pd.Series:
    """Assign each eligible parcel to one stratum.

    high_mismatch    LiDAR-building vs footprint symmetric-difference ratio >= q80
    heavy_vegetation (not high mismatch) canopy fraction around buildings >= q75
    clean_baseline   mismatch <= median and canopy <= median
    other            everything else (not sampled)"""
    mm = metrics[mismatch_col]
    vg = metrics[veg_col]
    mismatch_hi = mm.quantile(0.80) if mismatch_hi is None else mismatch_hi
    veg_hi = vg.quantile(0.75) if veg_hi is None else veg_hi
    s = pd.Series("other", index=metrics.index)
    s[(vg <= vg.median()) & (mm <= mm.median())] = "clean_baseline"
    s[vg >= veg_hi] = "heavy_vegetation"
    s[mm >= mismatch_hi] = "high_mismatch"
    return s


def sample_strata(strata: pd.Series, n_per=STRATA, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    chosen = []
    for s, n in n_per.items():
        idx = strata.index[strata == s].to_numpy()
        if len(idx) < n:
            raise ValueError(f"stratum {s} has only {len(idx)} parcels (< {n})")
        chosen.extend(rng.choice(idx, n, replace=False).tolist())
    return strata.loc[chosen]


def write_gt_template(path, parcels, strata_sample: pd.Series, strata_all: pd.Series,
                      seed: int, extra_meta: dict | None = None, parcel_id: str = "GPIN"):
    """Write the GeoPackage: 'parcels' (the stratified sample) + empty 'roof',
    'impervious' (with 'kind'), 'overhang' layers for digitizing in QGIS."""
    import geopandas as gpd

    check_crs(parcels)
    pop = strata_all.value_counts().to_dict()
    pop = {k: int(v) for k, v in pop.items() if k in STRATA}
    sample = parcels.loc[strata_sample.index, [parcel_id, "geometry"]].copy()
    sample["stratum"] = strata_sample.values
    sample["seed"] = seed
    sample["stratum_population"] = json.dumps(pop)
    sample["label_status"] = "todo"
    sample = sample.sort_values(["stratum", parcel_id]).reset_index(drop=True)
    sample["gt_id"] = np.arange(1, len(sample) + 1)
    meta = {"seed": seed, "strata_targets": STRATA, "stratum_population": pop, **(extra_meta or {})}
    sample["meta"] = json.dumps(meta, default=str)
    sample.to_file(path, layer="parcels", driver="GPKG")
    schemas = {
        "roof": {"gt_id": "int", "note": "str"},
        "impervious": {"gt_id": "int", "kind": "str", "note": "str"},
        "overhang": {"gt_id": "int", "note": "str"},
    }
    for name, cols in schemas.items():
        e = gpd.GeoDataFrame({c: pd.Series(dtype="int64" if t == "int" else "object")
                              for c, t in cols.items()}, geometry=gpd.GeoSeries([], crs=CRS), crs=CRS)
        e.to_file(path, layer=name, driver="GPKG", geometry_type="Polygon")
    return sample
