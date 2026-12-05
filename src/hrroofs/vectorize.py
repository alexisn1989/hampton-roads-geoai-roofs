"""Mask -> polygon conversion and cross-tile de-duplication (NMS)."""

from __future__ import annotations

import numpy as np

from .aoi import CRS


def mask_to_polygons(mask: np.ndarray, transform, simplify_ft: float = 0.5,
                     min_area_sqft: float = 20.0):
    """Polygons of the True region of a boolean mask (EPSG:2284 coordinates)."""
    from rasterio.features import shapes
    from shapely.geometry import shape

    mask = np.asarray(mask).astype(np.uint8)
    out = []
    for geom, val in shapes(mask, mask=mask.astype(bool), transform=transform, connectivity=4):
        if val != 1:
            continue
        g = shape(geom)
        if simplify_ft:
            g = g.simplify(simplify_ft, preserve_topology=True)
        if not g.is_valid:
            g = g.buffer(0)
        if g.area >= min_area_sqft:
            out.append(g)
    return out


def masks_to_gdf(masks, scores, transform, label: str, simplify_ft=0.5, min_area_sqft=20.0,
                 extra: dict | None = None):
    """Vectorize a stack of instance masks into a GeoDataFrame with label/score."""
    import geopandas as gpd

    rows, geoms = [], []
    for i, (m, s) in enumerate(zip(masks, scores, strict=True)):
        polys = mask_to_polygons(m, transform, simplify_ft, min_area_sqft)
        for p in polys:
            geoms.append(p)
            rows.append({"label": label, "score": float(s), "instance": i, **(extra or {})})
    if not geoms:
        return gpd.GeoDataFrame(columns=["label", "score", "instance", *(extra or {}).keys()],
                                geometry=[], crs=CRS)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=CRS)


def nms(gdf, iou_thr: float = 0.5, contain_thr: float = 0.8, by: str | None = "label"):
    """Greedy polygon NMS: drop a polygon that overlaps a higher-scoring kept polygon
    with IoU > ``iou_thr`` or is > ``contain_thr`` contained in it (either direction)."""
    from shapely import STRtree

    if gdf.empty:
        return gdf
    if by and by in gdf:
        parts = [nms(g, iou_thr, contain_thr, by=None) for _, g in gdf.groupby(by, sort=False)]
        import pandas as pd

        return type(gdf)(pd.concat(parts), crs=gdf.crs).reset_index(drop=True)
    order = np.argsort(-gdf["score"].to_numpy(), kind="stable")
    geoms = gdf.geometry.to_numpy()
    areas = np.array([g.area for g in geoms])
    tree = STRtree(geoms)
    kept, removed = [], np.zeros(len(gdf), bool)
    for i in order:
        if removed[i]:
            continue
        kept.append(i)
        for j in tree.query(geoms[i]):
            if j == i or removed[j]:
                continue
            inter = geoms[i].intersection(geoms[j]).area
            if inter <= 0:
                continue
            union = areas[i] + areas[j] - inter
            iou = inter / union if union else 0
            contain = inter / min(areas[i], areas[j]) if min(areas[i], areas[j]) else 0
            if iou > iou_thr or contain > contain_thr:
                removed[j] = True
    return gdf.iloc[sorted(kept)].reset_index(drop=True)


def union_by_label(gdf):
    """Dissolve overlapping polygons of the same label (for area accounting)."""
    if gdf.empty:
        return gdf
    d = gdf.dissolve(by="label", aggfunc={"score": "max"}).reset_index()
    return d.explode(index_parts=False).reset_index(drop=True)
