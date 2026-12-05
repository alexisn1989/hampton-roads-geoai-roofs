"""LAZ -> DTM, DSM, nDSM/CHM, multi-return share and class shares on the 3 ft grid.

Default path is laspy + numpy + rasterio (PDAL optional, see ``pipelines/``).

* points are read in chunks, reprojected once from the header CRS to EPSG:2284, clipped
* noise classes 7 (low noise) and 18 (high noise) and withheld points are dropped first
* DSM  = max Z of first returns per cell (``np.maximum.at``)
* DTM  = mean Z of class-2 ground per cell (``np.add.at`` sum / count)
* only NaN cells are filled (``rasterio.fill.fillnodata``; cKDTree nearest as fallback)
* nDSM = DSM - DTM clipped at 0; isolated single-cell spikes are removed before filling
* multi-return share = share of points with return_number < number_of_returns
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .aoi import CRS, Grid

log = logging.getLogger(__name__)

NOISE_CLASSES = (7, 18)
GROUND = 2
VEG_CLASSES = (3, 4, 5)
BUILDING = 6
GPS_EPOCH = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
ADJUSTED_GPS_OFFSET = 1e9


@dataclass
class GridAccumulator:
    """Streaming per-cell statistics for one grid."""

    grid: Grid
    dsm: np.ndarray = field(init=False)
    ground_sum: np.ndarray = field(init=False)
    ground_n: np.ndarray = field(init=False)
    n_all: np.ndarray = field(init=False)
    n_multi: np.ndarray = field(init=False)
    n_bldg: np.ndarray = field(init=False)
    n_veg: np.ndarray = field(init=False)
    n_noise_dropped: int = 0
    n_points: int = 0
    gps_min: float = np.inf
    gps_max: float = -np.inf

    def __post_init__(self):
        shape = self.grid.shape
        self.dsm = np.full(shape, -np.inf, dtype=np.float64)
        self.ground_sum = np.zeros(shape)
        self.ground_n = np.zeros(shape, dtype=np.int64)
        self.n_all = np.zeros(shape, dtype=np.int64)
        self.n_multi = np.zeros(shape, dtype=np.int64)
        self.n_bldg = np.zeros(shape, dtype=np.int64)
        self.n_veg = np.zeros(shape, dtype=np.int64)

    def add(self, x, y, z, cls, ret, nret, gps_time=None):
        x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
        cls, ret, nret = np.asarray(cls), np.asarray(ret), np.asarray(nret)
        noise = np.isin(cls, NOISE_CLASSES)
        self.n_noise_dropped += int(noise.sum())
        keep = ~noise
        row, col = self.grid.cell_index(x[keep], y[keep])
        inside = row >= 0
        if not inside.any():
            return
        row, col = row[inside], col[inside]
        z, cls = z[keep][inside], cls[keep][inside]
        ret, nret = ret[keep][inside], nret[keep][inside]
        self.n_points += len(z)
        if gps_time is not None and len(z):
            g = np.asarray(gps_time)[keep][inside]
            self.gps_min = min(self.gps_min, float(g.min()))
            self.gps_max = max(self.gps_max, float(g.max()))
        idx = (row, col)
        first = ret == 1
        np.maximum.at(self.dsm, (row[first], col[first]), z[first])
        g = cls == GROUND
        np.add.at(self.ground_sum, (row[g], col[g]), z[g])
        np.add.at(self.ground_n, (row[g], col[g]), 1)
        np.add.at(self.n_all, idx, 1)
        multi = ret < nret
        np.add.at(self.n_multi, (row[multi], col[multi]), 1)
        b = cls == BUILDING
        np.add.at(self.n_bldg, (row[b], col[b]), 1)
        v = np.isin(cls, VEG_CLASSES)
        np.add.at(self.n_veg, (row[v], col[v]), 1)

    def finalize(self, despike_ft: float = 30.0, fill: bool = True) -> dict:
        dsm = self.dsm.copy()
        dsm[~np.isfinite(dsm)] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            dtm = np.where(self.ground_n > 0, self.ground_sum / np.maximum(self.ground_n, 1), np.nan)
            share = lambda n: np.where(self.n_all > 0, n / np.maximum(self.n_all, 1), np.nan)  # noqa: E731
            multi = share(self.n_multi)
            bldg = share(self.n_bldg)
            veg = share(self.n_veg)
        n_spikes = 0
        if despike_ft:
            dsm, n_spikes = despike(dsm, despike_ft)
        dsm_filled_mask = np.isnan(dsm)
        dtm_filled_mask = np.isnan(dtm)
        if fill:
            dtm = fill_nan(dtm)
            dsm = fill_nan(dsm)
            dsm = np.where(np.isnan(dsm), dtm, dsm)
        ndsm = np.clip(dsm - dtm, 0, None)
        return {
            "dsm": dsm.astype(np.float32), "dtm": dtm.astype(np.float32),
            "ndsm": ndsm.astype(np.float32), "multi_return": multi.astype(np.float32),
            "bldg_share": bldg.astype(np.float32), "veg_share": veg.astype(np.float32),
            "density": (self.n_all / self.grid.res ** 2).astype(np.float32),
            "dsm_filled": dsm_filled_mask, "dtm_filled": dtm_filled_mask,
            "stats": {
                "points": self.n_points, "noise_dropped": self.n_noise_dropped,
                "spikes_removed": n_spikes,
                "dsm_nan_filled_cells": int(dsm_filled_mask.sum()),
                "dtm_nan_filled_cells": int(dtm_filled_mask.sum()),
                "acquisition_start": gps_to_date(self.gps_min),
                "acquisition_end": gps_to_date(self.gps_max),
            },
        }


def neighbour_max(a: np.ndarray) -> np.ndarray:
    """Max of the 8 neighbours of every cell (NaN-aware, NaN where none)."""
    p = np.pad(a, 1, constant_values=np.nan)
    h, w = a.shape
    stack = [p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(np.stack(stack), axis=0)


def despike(dsm: np.ndarray, threshold_ft: float = 30.0):
    """Blank isolated cells that stand > ``threshold_ft`` above all 8 neighbours.

    Roofs, trees and even chimneys at 3 ft cells have at least one neighbour within a
    few feet; birds, wires mis-labelled as returns and unclassified noise do not."""
    nb = neighbour_max(dsm)
    spike = np.isfinite(dsm) & np.isfinite(nb) & (dsm - nb > threshold_ft)
    out = dsm.copy()
    out[spike] = np.nan
    return out, int(spike.sum())


def fill_nan(a: np.ndarray, max_search_cells: int = 100) -> np.ndarray:
    """Fill only NaN cells (inverse-distance from valid edges); valid cells untouched."""
    nan = np.isnan(a)
    if not nan.any() or nan.all():
        return a.copy()
    out = a.copy()
    try:
        from rasterio.fill import fillnodata

        filled = fillnodata(np.where(nan, 0, a).astype(np.float32), mask=(~nan).astype(np.uint8),
                            max_search_distance=max_search_cells, smoothing_iterations=0)
        out[nan] = filled[nan]
    except Exception as e:  # pragma: no cover - fallback path
        log.warning("fillnodata failed (%s); falling back to cKDTree", e)
    still = np.isnan(out)
    if still.any():
        out[still] = _knn_fill(a, still)
    return out


def _knn_fill(a, target_mask):
    from scipy.spatial import cKDTree

    valid = ~np.isnan(a)
    vr, vc = np.nonzero(valid)
    tr, tc = np.nonzero(target_mask)
    tree = cKDTree(np.c_[vr, vc])
    _, i = tree.query(np.c_[tr, tc], k=1)
    return a[vr[i], vc[i]]


def gps_to_date(gps: float) -> str | None:
    """Adjusted-standard GPS time (LAS 1.4 global encoding bit) -> ISO date."""
    if not np.isfinite(gps):
        return None
    secs = gps + ADJUSTED_GPS_OFFSET if gps < 1e9 else gps
    return (GPS_EPOCH + dt.timedelta(seconds=secs)).date().isoformat()


def header_crs(path):
    """Horizontal CRS of a LAS/LAZ file (compound CRSs are reduced to the horizontal)."""
    import laspy
    from pyproj import CRS as PCRS

    with laspy.open(path) as f:
        crs = f.header.parse_crs()
    if crs is None:
        return None
    crs = PCRS.from_user_input(crs)
    if crs.is_compound:
        crs = crs.sub_crs_list[0]
    return crs


def make_transformer(src_crs):
    """Transformer to EPSG:2284, or None when it is the identity (same projection).

    The 2024 tiles are NAD83(2011) / Virginia South ftUS (EPSG:6595).  PROJ has no
    NAD83(2011)->NAD83 grid here, so this is a null datum shift; we still run it so the
    code path is the same for any input CRS."""
    from pyproj import CRS as PCRS
    from pyproj import Transformer

    if src_crs is None:
        log.warning("LAZ has no CRS; assuming EPSG:2284")
        return None
    if PCRS.from_user_input(src_crs).to_epsg() == 2284:
        return None
    return Transformer.from_crs(src_crs, CRS, always_xy=True)


def grid_laz(paths, grid: Grid, chunk_size: int = 2_000_000, despike_ft: float = 30.0) -> dict:
    """Stream LAZ files onto ``grid``; returns the product dict of :meth:`finalize`."""
    import laspy

    acc = GridAccumulator(grid)
    xmin, ymin, xmax, ymax = grid.bounds
    for p in paths:
        tr = make_transformer(header_crs(p))
        with laspy.open(p) as f:
            h = f.header
            if (h.maxs[0] < xmin - 500 or h.mins[0] > xmax + 500
                    or h.maxs[1] < ymin - 500 or h.mins[1] > ymax + 500) and tr is None:
                continue
            for pts in f.chunk_iterator(chunk_size):
                x, y = np.asarray(pts.x), np.asarray(pts.y)
                if tr is not None:
                    x, y = tr.transform(x, y)
                inb = (x >= xmin) & (x < xmax) & (y >= ymin) & (y < ymax)
                if "withheld" in pts.point_format.dimension_names:
                    inb &= ~np.asarray(pts.withheld, bool)
                if not inb.any():
                    continue
                gps = np.asarray(pts.gps_time)[inb] if "gps_time" in pts.point_format.dimension_names else None
                acc.add(x[inb], y[inb], np.asarray(pts.z)[inb], np.asarray(pts.classification)[inb],
                        np.asarray(pts.return_number)[inb], np.asarray(pts.number_of_returns)[inb], gps)
        log.info("gridded %s (%d pts so far)", Path(p).name, acc.n_points)
    return acc.finalize(despike_ft=despike_ft)


def roughness(dsm: np.ndarray) -> np.ndarray:
    """Local surface roughness: max - min of the 3x3 neighbourhood (ft).  Planar roofs
    stay low (a 12:12 pitch rises 6 ft across 3 cells); tree crowns are rough."""
    p = np.pad(dsm, 1, constant_values=np.nan)
    h, w = dsm.shape
    st = np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(st, 0) - np.nanmin(st, 0)


def upsample(a: np.ndarray, factor: int) -> np.ndarray:
    """Exact nearest-neighbour upsample of a nested grid (3 ft -> 1 ft)."""
    return np.repeat(np.repeat(a, factor, axis=0), factor, axis=1)


def write_raster(path, arr, grid: Grid, nodata=None, tags: dict | None = None, dtype=None):
    import rasterio

    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    dtype = dtype or arr.dtype.name
    if dtype == "bool":
        dtype = "uint8"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height,
                       count=arr.shape[0], dtype=dtype, crs=CRS, transform=grid.transform,
                       nodata=nodata, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256) as dst:
        dst.write(arr.astype(dtype))
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
    return path


def read_raster(path, band: int | None = 1):
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read(band) if band else src.read()
        t = src.transform
        g = Grid(t.c, t.f, src.width, src.height, t.a)
    return arr, g


def write_products(products: dict, grid: Grid, out_dir, tags: dict | None = None) -> dict:
    out = {}
    for name in ("dsm", "dtm", "ndsm", "multi_return", "bldg_share", "veg_share", "density"):
        out[name] = write_raster(Path(out_dir) / f"{name}_3ft.tif", products[name], grid,
                                 nodata=np.nan, tags=tags)
    return out
