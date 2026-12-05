"""Fusion rules: canopy overhang, footprint delta (possible additions), impervious ratio.

All geometry is EPSG:2284; thresholds are in feet / square feet.  Raster inputs are on the
1 ft grid (LiDAR products upsampled exactly from the nested 3 ft grid).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .aoi import CRS, Grid, check_crs

# ---------------------------------------------------------------- thresholds (ft / sqft)
OVERHANG_MARGIN_FT = 1.0          # CHM must exceed roof height by this much
SINGLE_RETURN_MAX = 0.15          # roof pixels used for the roof-height median
VEG_MULTI_RETURN_MIN = 0.30       # "high multi-return share" = vegetation
VEG_CLASS_SHARE_MIN = 0.30        # class 3-5 share alternative
NDVI_VEG_MIN = 0.20               # NAIP leaf-on vegetation
ADDITION_MIN_AREA_SQFT = 100.0
ADDITION_MIN_HEIGHT_FT = 8.0
ADDITION_MAX_MULTI_RETURN = 0.30
ADDITION_OPENING_FT = 4.0         # opening: drops pieces < ~8 ft wide (eaves, roof lean, 3 ft LiDAR steps)
LIDAR_BLDG_SHARE_MIN = 0.5
LIDAR_BLDG_MIN_HEIGHT_FT = 6.0
LIDAR_BLDG_MIN_AREA_SQFT = 100.0

# Permits that would cover new or expanded roofed area.
PERMIT_TYPES_RELEVANT = ("Building", "Zoning")
PERMIT_WORK_EXCLUDE = ("Reroof/Solar Panels", "Demolition", "Asbestos Abatement", "Homestay")

TIER_NO_PERMIT = "no permit on record"
TIER_PERMIT = "permit found"
TIER_UNVERIFIED = "height unverified"
KIND_ATTACHED = "attached to footprint"
KIND_MISSING = "not in footprint layer"
ATTACHED_MAX_GAP_FT = 3.0


# ------------------------------------------------------------------------ rasterizing
def rasterize_ids(geoms, grid: Grid, ids=None, dtype="int32") -> np.ndarray:
    """Burn polygons into an id raster (0 = background, i+1 or ``ids``).  Later
    polygons overwrite earlier ones where they overlap."""
    from rasterio.features import rasterize

    geoms = list(geoms)
    if not geoms:
        return np.zeros(grid.shape, dtype)
    ids = list(range(1, len(geoms) + 1)) if ids is None else list(ids)
    return rasterize(((g, int(i)) for g, i in zip(geoms, ids, strict=True) if g is not None
                      and not g.is_empty), out_shape=grid.shape, transform=grid.transform,
                     fill=0, dtype=dtype)


def rasterize_mask(geoms, grid: Grid) -> np.ndarray:
    return rasterize_ids(geoms, grid, ids=[1] * len(list(geoms)), dtype="uint8").astype(bool)


def _group_median(values: np.ndarray, labels: np.ndarray, n: int, select=None) -> np.ndarray:
    """Median of ``values`` per label 1..n (NaN where a label has no valid values)."""
    m = (labels > 0) & np.isfinite(values)
    if select is not None:
        m &= select
    lab, val = labels[m], values[m]
    out = np.full(n + 1, np.nan)
    if lab.size == 0:
        return out[1:]
    order = np.lexsort((val, lab))
    lab, val = lab[order], val[order]
    starts = np.searchsorted(lab, np.arange(1, n + 1), "left")
    ends = np.searchsorted(lab, np.arange(1, n + 1), "right")
    for i, (s, e) in enumerate(zip(starts, ends, strict=True), start=1):
        if e > s:
            out[i] = np.median(val[s:e])
    return out[1:]


def _group_count(mask: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(labels[mask & (labels > 0)].ravel(), minlength=n + 1)[1:n + 1]


# --------------------------------------------------------------------------- overhang
@dataclass
class Rasters:
    """The 1 ft fusion stack.  ``chm`` is the nDSM; optional layers may be None."""

    grid: Grid
    chm: np.ndarray
    multi_return: np.ndarray
    veg_share: np.ndarray | None = None
    bldg_share: np.ndarray | None = None
    tree_mask: np.ndarray | None = None   # LangSAM "tree", bool
    ndvi: np.ndarray | None = None        # NAIP leaf-on NDVI
    ndvi_leafoff: np.ndarray | None = None  # VBMP 2025 colour-infrared NDVI (leaf-off)


def vegetation_leafoff(r: Rasters) -> np.ndarray:
    veg = np.nan_to_num(r.multi_return) >= VEG_MULTI_RETURN_MIN
    if r.veg_share is not None:
        veg |= np.nan_to_num(r.veg_share) >= VEG_CLASS_SHARE_MIN
    if r.tree_mask is not None:
        veg &= r.tree_mask
    return veg


def canopy_overhang(roofs, r: Rasters, id_col: str | None = None):
    """Per-roof overhang.  Adds columns:

    roof_ht_ft            median nDSM of single-return pixels in the roof
    overhang_leafoff_pct  % roof where CHM > roof_ht + 1 ft AND leaf-off vegetation
                          (multi-return share / class 3-5, AND LangSAM tree when present)
    overhang_leafon_pct   % roof where NAIP (leaf-on) NDVI >= 0.20
    """
    check_crs(roofs)
    out = roofs.copy()
    n = len(out)
    labels = rasterize_ids(out.geometry, r.grid)
    single = np.nan_to_num(r.multi_return, nan=1.0) <= SINGLE_RETURN_MAX
    ht = _group_median(r.chm, labels, n, select=single)
    ht_all = _group_median(r.chm, labels, n)
    ht = np.where(np.isfinite(ht), ht, ht_all)
    total = _group_count(np.ones_like(labels, bool), labels, n)
    ht_px = np.concatenate([[np.inf], ht])[labels]
    over = (np.nan_to_num(r.chm) > ht_px + OVERHANG_MARGIN_FT) & vegetation_leafoff(r)
    leafoff = _group_count(over, labels, n)
    out["roof_ht_ft"] = ht
    out["roof_px"] = total
    with np.errstate(invalid="ignore", divide="ignore"):
        out["overhang_leafoff_pct"] = np.where(total > 0, 100.0 * leafoff / total, np.nan)
        if r.ndvi is not None:
            # NDVI only: the LangSAM tree mask comes from leaf-off imagery, so it would
            # suppress exactly the leaf-on crown extent this variant is meant to capture.
            veg_on = np.nan_to_num(r.ndvi) >= NDVI_VEG_MIN
            leafon = _group_count(veg_on, labels, n)
            out["overhang_leafon_pct"] = np.where(total > 0, 100.0 * leafon / total, np.nan)
        else:
            out["overhang_leafon_pct"] = np.nan
    out["tree_mask_used"] = r.tree_mask is not None
    return out


def overhang_by_parcel(roof_overhang, parcels, parcel_id: str = "GPIN"):
    """Roof-area-weighted overhang % per parcel (roof assigned by largest overlap)."""
    a = assign_parcel(roof_overhang, parcels, parcel_id)
    a = a[a[parcel_id].notna()]
    w = a["roof_px"].astype(float)
    g = a.assign(w=w, lo=a["overhang_leafoff_pct"] * w, ln=a["overhang_leafon_pct"] * w)
    s = g.groupby(parcel_id)[["w", "lo", "ln"]].sum(min_count=1)
    return pd.DataFrame({
        "roof_sqft": s["w"] * 1.0,
        "overhang_leafoff_pct": s["lo"] / s["w"],
        "overhang_leafon_pct": s["ln"] / s["w"],
    }).reset_index()


# ------------------------------------------------------------------------ parcel join
def assign_parcel(gdf, parcels, parcel_id: str = "GPIN"):
    """Attach the parcel with the largest overlap to each feature."""
    check_crs(gdf)
    check_crs(parcels)
    out = gdf.copy()
    out[parcel_id] = None
    if out.empty:
        return out
    left = out[["geometry"]].reset_index(names="_fid")
    inter = left.overlay(parcels[[parcel_id, "geometry"]], how="intersection", keep_geom_type=True)
    if inter.empty:
        return out
    inter["_a"] = inter.geometry.area
    best = inter.sort_values("_a").groupby("_fid").tail(1).set_index("_fid")[parcel_id]
    out.loc[best.index, parcel_id] = best.values
    return out


# ---------------------------------------------------------------------- footprint delta
def _to_date(d):
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return None
    if isinstance(d, dt.date):
        return d if not isinstance(d, dt.datetime) else d.date()
    return pd.Timestamp(d).date()


def relevant_permits(permits: pd.DataFrame, since) -> pd.DataFrame:
    """Building/zoning permits that could cover roofed area, applied/issued on or after
    ``since`` (the footprint layer date)."""
    if permits is None or len(permits) == 0:
        return pd.DataFrame(columns=["gpin", "permit_number", "type", "work_type", "issue_date",
                                     "application_date"])
    p = permits.copy()
    since = pd.Timestamp(_to_date(since))
    when = pd.to_datetime(p["issue_date"], errors="coerce").fillna(
        pd.to_datetime(p["application_date"], errors="coerce"))
    keep = (p["type"].isin(PERMIT_TYPES_RELEVANT) & ~p["work_type"].fillna("").isin(PERMIT_WORK_EXCLUDE)
            & (when >= since))
    return p[keep]


def footprint_delta(roofs, footprints, parcels, permits, r: Rasters, *, lidar_date, imagery_date,
                    footprint_date, parcel_id: str = "GPIN", addresses: pd.DataFrame | None = None,
                    opening_ft: float = ADDITION_OPENING_FT, ndvi_leafoff_max: float | None = None):
    """Candidate additions: AI roof minus official footprint, filtered and tiered.

    ``kind`` separates a piece touching an official footprint at least as large as itself
    (``attached to footprint``: the possible-addition case) from a free-standing structure the footprint layer lacks
    (``not in footprint layer``: whole houses, garages, sheds).

    With ``ndvi_leafoff_max`` and ``r.ndvi_leafoff``, pieces whose median leaf-off NDVI
    exceeds it are dropped: evergreen crowns are single-return and smooth enough to pass
    the LiDAR tests, but roofs are never green in March, while bare deciduous branches
    over a real addition are not green either.

    Pieces must be > 100 sqft (after a ``opening_ft`` morphological opening that removes
    registration slivers), with median nDSM > 8 ft and low multi-return share.  If the
    LiDAR predates the imagery, pieces failing the height test are kept as
    ``height unverified`` (they may have been built after the flight) instead of dropped.
    Tier: ``permit found`` when the parcel has a relevant permit on/after the footprint
    layer date, else ``no permit on record``.  This is a candidate list for review, not
    a finding of wrongdoing; no owner information is attached."""
    import geopandas as gpd
    from shapely.ops import unary_union

    check_crs(roofs)
    check_crs(footprints)
    cols = [parcel_id, "address", "kind", "area_sqft", "ndsm_med_ft", "multi_return_med",
            "ndvi_leafoff_med", "tier",
            "height_verified", "n_permits", "permit_numbers", "roof_source"]
    empty = gpd.GeoDataFrame(columns=cols, geometry=[], crs=CRS)
    if roofs.empty:
        return empty
    fp_geoms = footprints.geometry.values
    tree = footprints.sindex if len(footprints) else None
    pieces = []
    for idx, row in roofs.iterrows():
        g = row.geometry
        near = tree.query(g, predicate="intersects") if tree is not None else []
        d = g.difference(unary_union(fp_geoms[near])) if len(near) else g
        if d.is_empty:
            continue
        if opening_ft:
            d = d.buffer(-opening_ft, join_style="mitre").buffer(opening_ft, join_style="mitre")
        for part in getattr(d, "geoms", [d]):
            if part.geom_type == "Polygon" and part.area > ADDITION_MIN_AREA_SQFT:
                # attached = touches a footprint at least as large as the piece (an addition
                # is smaller than its house; a whole missing house next to a small garage
                # footprint is not an addition)
                touch = any(part.distance(fp_geoms[i]) <= ATTACHED_MAX_GAP_FT
                            and fp_geoms[i].area >= part.area
                            for i in (tree.query(part.buffer(ATTACHED_MAX_GAP_FT)) if tree is not None else []))
                pieces.append({"roof_idx": idx, "roof_source": row.get("source", "sam"),
                               "kind": KIND_ATTACHED if touch else KIND_MISSING,
                               "geometry": part})
    if not pieces:
        return empty
    gdf = gpd.GeoDataFrame(pieces, crs=CRS)
    labels = rasterize_ids(gdf.geometry, r.grid)
    n = len(gdf)
    gdf["ndsm_med_ft"] = _group_median(r.chm, labels, n)
    gdf["multi_return_med"] = _group_median(r.multi_return, labels, n)
    gdf["area_sqft"] = gdf.geometry.area
    if r.ndvi_leafoff is not None:
        gdf["ndvi_leafoff_med"] = _group_median(r.ndvi_leafoff, labels, n)
        if ndvi_leafoff_max is not None:
            gdf = gdf[~(gdf["ndvi_leafoff_med"] > ndvi_leafoff_max)].copy()
    else:
        gdf["ndvi_leafoff_med"] = np.nan
    low_mr = gdf["multi_return_med"].fillna(1.0) < ADDITION_MAX_MULTI_RETURN
    ht_ok = (gdf["ndsm_med_ft"] > ADDITION_MIN_HEIGHT_FT) & low_mr
    lidar_older = (_to_date(lidar_date) is not None and _to_date(imagery_date) is not None
                   and _to_date(lidar_date) < _to_date(imagery_date))
    from_imagery = gdf["roof_source"].ne("lidar_baseline")
    # Too low in the (older) LiDAR but not vegetation there: may have been built after
    # the flight.  Where LiDAR saw a tree (high multi-return) the piece is dropped.
    unverified = ~ht_ok & low_mr & lidar_older & from_imagery
    gdf = gdf[ht_ok | unverified].copy()
    gdf["height_verified"] = ht_ok[gdf.index]
    if gdf.empty:
        return empty
    gdf = assign_parcel(gdf, parcels, parcel_id)
    rel = relevant_permits(permits, footprint_date)
    by_parcel = rel.groupby("gpin")["permit_number"].apply(lambda s: sorted(set(s))).to_dict()
    gdf["permit_numbers"] = gdf[parcel_id].map(lambda p: ";".join(by_parcel.get(p, [])))
    gdf["n_permits"] = gdf[parcel_id].map(lambda p: len(by_parcel.get(p, [])))
    gdf["tier"] = np.where(~gdf["height_verified"], TIER_UNVERIFIED,
                           np.where(gdf["n_permits"] > 0, TIER_PERMIT, TIER_NO_PERMIT))
    if addresses is not None and len(addresses):
        amap = addresses.drop_duplicates("gpin").set_index("gpin")["address"]
        gdf["address"] = gdf[parcel_id].map(amap)
    else:
        gdf["address"] = None
    return gdf[cols + ["geometry"]].reset_index(drop=True)


# -------------------------------------------------------------------- impervious ratio
def impervious_by_parcel(parcels, roofs=None, driveways=None, patios_pools=None, pools=None,
                         parcel_id: str = "GPIN"):
    """(roofs ∪ driveways ∪ patios/pools) ∩ parcel ÷ parcel area, pools separately."""
    from shapely.ops import unary_union

    check_crs(parcels)

    def u(g):
        if g is None or len(g) == 0:
            return None
        check_crs(g)
        return unary_union(g.geometry.values)

    imp = [x for x in (u(roofs), u(driveways), u(patios_pools)) if x is not None]
    imp = unary_union(imp) if imp else None
    pool = u(pools)
    rows = []
    for pid, geom in zip(parcels[parcel_id], parcels.geometry, strict=True):
        a = geom.area
        ia = geom.intersection(imp).area if imp is not None else 0.0
        pa = geom.intersection(pool).area if pool is not None else 0.0
        rows.append({parcel_id: pid, "parcel_sqft": a, "impervious_sqft": ia,
                     "impervious_ratio": ia / a if a else np.nan, "pool_sqft": pa})
    return pd.DataFrame(rows)


def impervious_spectral_baseline(parcels, grid: Grid, ndvi, ndsm, parcel_id: str = "GPIN",
                                 ndvi_max: float = 0.10):
    """Non-AI baseline: parcel share of pixels with NAIP NDVI < ``ndvi_max`` (no
    vegetation) — roofs, pavement, bare soil.  Shown next to the SAM ratio, never instead."""
    labels = rasterize_ids(parcels.geometry, grid)
    n = len(parcels)
    nonveg = np.nan_to_num(ndvi, nan=1.0) < ndvi_max
    total = _group_count(np.ones_like(labels, bool), labels, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = _group_count(nonveg, labels, n) / total
    return pd.DataFrame({parcel_id: parcels[parcel_id].values, "impervious_ratio_ndvi": ratio})


# ------------------------------------------------------------------ LiDAR roof baseline
def lidar_building_polygons(bldg_share, ndsm, grid3: Grid, multi_return=None, rough=None,
                            simplify_ft: float = 1.5):
    """Baseline roofs from LiDAR alone, on the 3 ft grid.

    * ``class6`` mode (when the delivery has building classification): class-6 share
      >= 0.5 and nDSM >= 6 ft.
    * ``ndsm`` mode (the 2024 Hampton Roads delivery only has classes 1/2/7/18): nDSM
      >= 6 ft, multi-return share <= 0.25 and 3x3 roughness <= 8 ft (rejects evergreen
      crowns), opened by one cell, then grown one cell into roof-edge cells (mixed
      returns) that are still >= 6 ft.
    Polygons >= 100 sqft.  Returns (GeoDataFrame, mode)."""
    import geopandas as gpd

    from .vectorize import mask_to_polygons

    h = np.nan_to_num(ndsm) >= LIDAR_BLDG_MIN_HEIGHT_FT
    has_class6 = np.mean(np.nan_to_num(bldg_share) >= LIDAR_BLDG_SHARE_MIN) > 0.01
    if has_class6 or multi_return is None:
        mode = "class6"
        m = _binary_open((np.nan_to_num(bldg_share) >= LIDAR_BLDG_SHARE_MIN) & h)
    else:
        mode = "ndsm"
        core = h & (np.nan_to_num(multi_return, nan=1.0) <= 0.25)
        if rough is not None:
            core &= np.nan_to_num(rough, nan=99) <= 8.0
        core = _binary_open(core)
        m = core | (_dilate(core) & h & (np.nan_to_num(multi_return, nan=1.0) <= 0.6))
    polys = mask_to_polygons(m, grid3.transform, simplify_ft, LIDAR_BLDG_MIN_AREA_SQFT)
    g = gpd.GeoDataFrame({"label": "roof", "score": 1.0, "source": "lidar_baseline",
                          "lidar_mode": mode}, index=range(len(polys)), geometry=polys, crs=CRS)
    return g


def _dilate(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, 1, constant_values=False)
    h, w = m.shape
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def _binary_open(m: np.ndarray) -> np.ndarray:
    """3x3 binary opening in numpy (erode then dilate)."""
    def neigh(a, op):
        p = np.pad(a, 1, constant_values=False)
        h, w = a.shape
        out = a.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                out = op(out, p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
        return out

    return neigh(neigh(m, np.logical_and), np.logical_or)


def ndvi_from_naip(naip: np.ndarray) -> np.ndarray:
    """NDVI from a (4, H, W) R,G,B,NIR array."""
    red = naip[0].astype(np.float32)
    nir = naip[3].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (nir - red) / (nir + red)
    v[(nir + red) == 0] = np.nan
    return v
