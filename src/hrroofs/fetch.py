"""Clients for the public data sources (no API keys).

* ArcGIS REST: feature ``query`` (paged) and map/image ``export`` (tiled into a mosaic)
* USGS TNM Access API for 3DEP LiDAR point-cloud tiles (with a 2024-project guard)
* Entwine Point Tile (EPT) for older 3DEP collections (explicit opt-in only)
* Socrata (data.norfolk.gov) with explicit column whitelists

Everything is cached under the gitignored ``data/`` directory and every request goes
through a session with retry/backoff (USGS rockyweb answers bursts with HTTP 429).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .aoi import CRS, CRS_EPSG, Grid, data_dir

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- sources
VGIN_VBMP = "https://vginmaps.vdem.virginia.gov/arcgis/rest/services/VBMP_Imagery/{service}/MapServer"
VGIN_DEFAULT_SERVICE = "VBMP2025_WGS"  # Spring 2025 leaf-off, eastern Virginia (incl. Norfolk)
NAIP_URL = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"
TNM_PRODUCTS = "https://tnmaccess.nationalmap.gov/api/v1/products"
FOOTPRINTS_URL = (
    "https://geo.hrsd.com/hrgeo/rest/services/regionalgis/BuildingFootprintsFloodCalc/MapServer/0"
)
PARCELS_URL = "https://gisshare.norfolk.gov/pubserver/rest/services/OpenData/Parcels/MapServer/1"
SOCRATA = "https://data.norfolk.gov/resource/{dataset}.json"
PERMITS_DATASET = "fahm-yuh4"
ASSESSMENT_FY27_DATASET = "qva7-tzrf"
EPT_OLD_FEMA = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/VA_FEMA_SouthernCities_2011/ept.json"

# 2024 Hampton Roads 3DEP collection.  On TNM the work unit is published as project
# "VA_HamptonRoads_B23", sub-project "VA_HamptonRoads_1_B23" (USGS 3DEP work unit 300645,
# flown Jan-Mar 2024).  Older collections over Larchmont: Norfolk_VA_LiDAR/VA_Norfolk_2013
# and the 2011 FEMA Southern Cities EPT.
LIDAR_2024_PROJECT = "VA_HamptonRoads_B23"
LIDAR_2024_SUBPROJECT = "VA_HamptonRoads_1_B23"
OLD_LIDAR_PROJECTS = ("Norfolk_VA_LiDAR", "VA_Norfolk_2013", "VA_FEMA_SouthernCities_2011")

# Assessment columns we are allowed to read.  Owner / grantor / grantee / legal
# description are never requested.
ASSESSMENT_COLUMNS = (
    "lrsn", "parcel_id", "gpin", "property_street_number", "property_street_direction",
    "property_street_name", "property_street_type", "property_street_suffix", "unit_number",
    "property_class_description", "property_use", "land_square_footage",
    "improvement_year_built", "effective_year",
)
FORBIDDEN_COLUMNS = ("owner", "grantor", "grantee", "legal_description")
PERMIT_COLUMNS = (
    "permit_number", "address", "gpin", "tax_account", "type", "work_type", "use_type",
    "status", "application_date", "issue_date", "finaled_date", "square_footage",
    "latitude", "longitude",
)

USER_AGENT = "hrroofs/0.1 (research; public data)"


class FetchError(RuntimeError):
    pass


class OldLidarError(FetchError):
    """Raised when only pre-2024 LiDAR matches and --allow-old-lidar was not given."""


# --------------------------------------------------------------------------- session
def make_session(total_retries: int = 6, backoff: float = 2.0) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=total_retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST", "HEAD"}),
        respect_retry_after_header=True,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=8))
    s.headers["User-Agent"] = USER_AGENT
    return s


_SESSION: requests.Session | None = None


def session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = make_session()
    return _SESSION


def get(url, params=None, *, expect=None, attempts: int = 5, timeout=120, stream=False):
    """GET with an extra content-level retry: some servers return an HTML throttle page
    with status 200; ``expect`` ('json', 'image', 'laz') lets us detect that and back off."""
    last = None
    for i in range(attempts):
        try:
            r = session().get(url, params=params, timeout=timeout, stream=stream)
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
            if expect == "json":
                d = r.json()
                if isinstance(d, dict) and "error" in d:
                    raise FetchError(f"{url}: {d['error']}")
                return d
            if expect in ("image", "laz") and "text/html" in ctype:
                raise FetchError(f"{url}: got HTML instead of {expect}")
            return r
        except (requests.RequestException, FetchError, ValueError) as e:
            last = e
            wait = min(60, 2 ** (i + 1))
            log.warning("GET %s failed (%s); retry in %ss", url, e, wait)
            time.sleep(wait)
    raise FetchError(f"giving up on {url}: {last}")


def _cache_key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------- ArcGIS query
def arcgis_query(layer_url: str, bounds=None, where: str = "1=1", out_fields="*",
                 page_size: int = 1000, cache: str | None = None):
    """Query an ArcGIS feature layer into a GeoDataFrame in EPSG:2284 (paged)."""
    import geopandas as gpd

    if cache:
        path = data_dir("raw") / cache
        if path.exists():
            return gpd.read_file(path)
    if isinstance(out_fields, (list, tuple)):
        out_fields = ",".join(out_fields)
    params = {
        "where": where, "outFields": out_fields, "outSR": CRS_EPSG, "f": "geojson",
        "returnGeometry": "true", "resultRecordCount": page_size,
    }
    if bounds is not None:
        params.update({
            "geometry": ",".join(str(v) for v in bounds), "geometryType": "esriGeometryEnvelope",
            "inSR": CRS_EPSG, "spatialRel": "esriSpatialRelIntersects",
        })
    feats, offset = [], 0
    while True:
        params["resultOffset"] = offset
        d = get(f"{layer_url}/query", params, expect="json")
        batch = d.get("features", [])
        feats.extend(batch)
        exceeded = d.get("exceededTransferLimit") or d.get("properties", {}).get(
            "exceededTransferLimit")
        if not batch or (not exceeded and len(batch) < page_size):
            break
        offset += len(batch)
    if not feats:
        gdf = gpd.GeoDataFrame(geometry=[], crs=CRS)
    else:
        gdf = gpd.GeoDataFrame.from_features(feats, crs=CRS)
    gdf = gdf[gdf.geometry.notna()].reset_index(drop=True)
    gdf["geometry"] = gdf.geometry.make_valid()
    if cache:
        gdf.to_file(data_dir("raw") / cache, driver="GeoJSON")
    return gdf


# -------------------------------------------------------------------- ArcGIS export
def _export_chunk(service_url: str, kind: str, bbox, size, extra: dict):
    """Fetch one export chunk and return (array[bands,h,w], returned extent)."""
    import rasterio
    from rasterio.io import MemoryFile

    op = "exportImage" if kind == "image" else "export"
    params = {
        "bbox": ",".join(f"{v:.4f}" for v in bbox), "bboxSR": CRS_EPSG, "imageSR": CRS_EPSG,
        "size": f"{size[0]},{size[1]}", "f": "json",
    }
    params.update(extra)
    meta = get(f"{service_url}/{op}", params, expect="json")
    ext = meta.get("extent", {})
    got = (ext.get("xmin"), ext.get("ymin"), ext.get("xmax"), ext.get("ymax"))
    if any(v is None for v in got) or max(abs(a - b) for a, b in zip(got, bbox, strict=True)) > 0.01:
        raise FetchError(f"server changed export extent: asked {bbox}, got {got}")
    if (meta.get("width"), meta.get("height")) != tuple(size):
        raise FetchError(f"server changed export size: {meta.get('width')}x{meta.get('height')}")
    r = get(meta["href"], expect="image")
    with rasterio.Env(), MemoryFile(io.BytesIO(r.content)) as mf, mf.open() as src:
        arr = src.read()
    if arr.shape[1:] != (size[1], size[0]):
        raise FetchError(f"unexpected chunk shape {arr.shape}")
    return arr


def arcgis_export_mosaic(service_url: str, grid: Grid, out_path: Path, kind: str = "map",
                         max_px: int = 4000, extra: dict | None = None, bands=None,
                         tags: dict | None = None) -> Path:
    """Export a MapServer (kind='map') or ImageServer (kind='image') onto ``grid``.

    The request is split into chunks of at most ``max_px`` pixels per side; every chunk's
    bbox is an exact multiple of the grid resolution, so chunks are written in place
    without resampling.  The server does the one reprojection into EPSG:2284."""
    import rasterio
    from rasterio.windows import Window

    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    extra = dict(extra or {})
    if kind == "map":
        extra.setdefault("format", "tiff")
        extra.setdefault("transparent", "false")
    else:
        extra.setdefault("format", "tiff")
        extra.setdefault("pixelType", "U8")
        extra.setdefault("interpolation", "RSP_BilinearInterpolation")
    profile = None
    tmp = out_path.with_suffix(".part.tif")
    dst = None
    try:
        for r0 in range(0, grid.height, max_px):
            for c0 in range(0, grid.width, max_px):
                h = min(max_px, grid.height - r0)
                w = min(max_px, grid.width - c0)
                xmin = grid.xmin + c0 * grid.res
                ymax = grid.ymax - r0 * grid.res
                bbox = (xmin, ymax - h * grid.res, xmin + w * grid.res, ymax)
                arr = _export_chunk(service_url, kind, bbox, (w, h), extra)
                if bands is not None:
                    arr = arr[list(bands)]
                if dst is None:
                    profile = dict(driver="GTiff", width=grid.width, height=grid.height,
                                   count=arr.shape[0], dtype=arr.dtype.name, crs=CRS,
                                   transform=grid.transform, tiled=True, blockxsize=512,
                                   blockysize=512, compress="deflate", predictor=2,
                                   interleave="pixel", BIGTIFF="IF_SAFER")
                    dst = rasterio.open(tmp, "w", **profile)
                dst.write(arr, window=Window(c0, r0, w, h))
                log.info("export chunk r%d c%d ok", r0, c0)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
    finally:
        if dst is not None:
            dst.close()
    tmp.replace(out_path)
    return out_path


def fetch_vgin(grid: Grid, service: str = VGIN_DEFAULT_SERVICE, out: Path | None = None) -> Path:
    """VBMP true-colour orthoimagery on the 1 ft grid (RGB, alpha dropped)."""
    out = out or data_dir("raw") / f"vgin_{service}_{int(grid.res)}ft.tif"
    url = VGIN_VBMP.format(service=service)
    info = get(url, {"f": "json"}, expect="json")
    return arcgis_export_mosaic(url, grid, out, kind="map", bands=(0, 1, 2),
                                tags={"source": url, "description": info.get("description", "")[:500]})


def naip_latest(point_xy, max_records: int = 5) -> list[dict]:
    """NAIP source scenes under a point (EPSG:2284), newest first."""
    d = get(f"{NAIP_URL}/query", {
        "where": "Category = 1", "geometry": f"{point_xy[0]},{point_xy[1]}",
        "geometryType": "esriGeometryPoint", "inSR": CRS_EPSG,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "Name,Year,acquisition_date,resolution_value,band_count,State",
        "returnGeometry": "false", "orderByFields": "acquisition_date DESC", "f": "json",
    }, expect="json")
    rows = [f["attributes"] for f in d.get("features", [])][:max_records]
    for r in rows:
        if r.get("acquisition_date"):
            r["acquisition_date"] = time.strftime("%Y-%m-%d", time.gmtime(r["acquisition_date"] / 1000))
    return rows


def fetch_naip(grid_1ft: Grid, res: float = 2.0, out: Path | None = None) -> Path:
    """NAIP 4-band (R,G,B,NIR) reprojected server-side into EPSG:2284 at ``res`` ft.

    NAIP's native ~0.6 m (2 ft) cells are exported on a 2 ft grid that nests in the
    project lattice; :func:`hrroofs.lidar.upsample` puts it on the 1 ft grid."""
    g = Grid.from_bounds(grid_1ft.bounds, res)
    out = out or data_dir("raw") / f"naip_{int(res)}ft.tif"
    cx = (grid_1ft.bounds[0] + grid_1ft.bounds[2]) / 2
    cy = (grid_1ft.bounds[1] + grid_1ft.bounds[3]) / 2
    scenes = naip_latest((cx, cy))
    return arcgis_export_mosaic(NAIP_URL, g, out, kind="image",
                                tags={"source": NAIP_URL, "scenes": json.dumps(scenes)})


# -------------------------------------------------------------------------- LiDAR
@dataclass
class LidarTile:
    title: str
    url: str
    size: int
    publication_date: str
    bbox: tuple | None = None

    @property
    def project(self) -> str:
        parts = self.url.split("/Projects/")
        return parts[1].split("/")[0] if len(parts) > 1 else ""

    @property
    def subproject(self) -> str:
        parts = self.url.split("/Projects/")
        return parts[1].split("/")[1] if len(parts) > 1 else ""

    @property
    def is_2024(self) -> bool:
        return self.project == LIDAR_2024_PROJECT or self.subproject == LIDAR_2024_SUBPROJECT


def tnm_lidar_tiles(bbox_ll, max_items: int = 200) -> list[LidarTile]:
    """All 3DEP LPC tiles intersecting a lon/lat bbox (xmin, ymin, xmax, ymax)."""
    d = get(TNM_PRODUCTS, {
        "bbox": ",".join(str(v) for v in bbox_ll), "datasets": "Lidar Point Cloud (LPC)",
        "max": max_items, "outputFormat": "JSON",
    }, expect="json")
    out = []
    for it in d.get("items", []):
        bb = it.get("boundingBox") or {}
        out.append(LidarTile(it["title"], it["downloadURL"], int(it.get("sizeInBytes") or 0),
                             it.get("publicationDate", ""),
                             (bb.get("minX"), bb.get("minY"), bb.get("maxX"), bb.get("maxY"))))
    return out


def select_lidar_tiles(tiles: list[LidarTile], allow_old: bool = False) -> tuple[list[LidarTile], str]:
    """Pick the 2024 Hampton Roads tiles; fail loudly if only older data matches.

    Returns (tiles, label).  With ``allow_old`` the newest older project is used and the
    label says so, so it is recorded in every output."""
    new = [t for t in tiles if t.is_2024]
    if new:
        return new, f"{LIDAR_2024_PROJECT}/{LIDAR_2024_SUBPROJECT} (3DEP 2024 Hampton Roads)"
    old_names = sorted({t.project for t in tiles})
    if not allow_old:
        raise OldLidarError(
            "No 2024 Hampton Roads (VA_HamptonRoads_B23) LiDAR tiles matched the AOI; only "
            f"older projects {old_names} are available.  Re-run with allow_old_lidar=True "
            "(--allow-old-lidar) to use them; the choice is recorded in all outputs.")
    if not tiles:
        raise FetchError("no LiDAR tiles at all for the AOI")
    newest = max(tiles, key=lambda t: t.publication_date)
    chosen = [t for t in tiles if t.project == newest.project]
    return chosen, f"OLD LIDAR: {newest.project} (explicit --allow-old-lidar)"


def lidar_tile_grid_bounds(tile: LidarTile):
    """Tile bounds in EPSG:2284 ft parsed from the 2024 naming scheme
    ``..._B23_XXXXXX_YYYYY.laz`` (x/100, y/100 of the lower-left corner, 2500 ft tiles)."""
    stem = tile.url.rsplit("/", 1)[-1].removesuffix(".laz")
    try:
        x, y = stem.split("_")[-2:]
        x0, y0 = int(x) * 100.0, int(y) * 100.0
    except ValueError:
        return None
    return (x0, y0, x0 + 2500.0, y0 + 2500.0)


def download(url: str, dest: Path, expect: str = "laz", chunk: int = 1 << 20,
             attempts: int = 30) -> Path:
    """Stream a file to ``dest`` (skips if present), resuming a ``.part`` file with HTTP
    Range requests and validating the LAS signature.  USGS rockyweb serves one
    connection per client at ~100-150 KB/s and answers extra connections with 429, so
    downloads are sequential and resumable."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = None
    for attempt in range(attempts):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            r = session().get(url, headers=headers, stream=True, timeout=300)
            if r.status_code == 416:  # already complete
                pass
            else:
                if r.status_code in (429, 503):
                    raise FetchError(f"HTTP {r.status_code}")
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", ""):
                    raise FetchError("got HTML instead of data")
                if have and r.status_code != 206:
                    have = 0  # server ignored Range: start over
                cr = r.headers.get("content-range", "")
                if "/" in cr:
                    total = int(cr.rsplit("/", 1)[1])
                elif r.headers.get("content-length"):
                    total = have + int(r.headers["content-length"])
                with open(tmp, "ab" if have else "wb") as f:
                    for b in r.iter_content(chunk):
                        f.write(b)
            size = tmp.stat().st_size
            if total is not None and size < total:
                raise FetchError(f"short read {size}/{total}")
            if expect == "laz":
                with open(tmp, "rb") as f:
                    if f.read(4) != b"LASF":
                        tmp.unlink()
                        raise FetchError(f"{url}: not a LAS/LAZ file")
            tmp.replace(dest)
            return dest
        except (FetchError, requests.RequestException) as e:
            wait = min(120, 5 * 2 ** min(attempt, 5))
            log.warning("download %s: %s (attempt %d), retry in %ss", dest.name, e, attempt + 1, wait)
            time.sleep(wait)
    raise FetchError(f"download failed: {url}")


def fetch_lidar(aoi_geom_2284, allow_old_lidar: bool = False, out_dir: Path | None = None):
    """Download the LiDAR tiles intersecting the AOI polygon (EPSG:2284 shapely geometry
    or bounds tuple).  Returns (paths, label, tiles)."""
    from pyproj import Transformer
    from shapely.geometry import box

    geom = box(*aoi_geom_2284) if isinstance(aoi_geom_2284, (tuple, list)) else aoi_geom_2284
    b = geom.bounds
    tr = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]])
    bbox_ll = (min(lon), min(lat), max(lon), max(lat))
    tiles, label = select_lidar_tiles(tnm_lidar_tiles(bbox_ll), allow_old_lidar)
    keep = []
    for t in tiles:
        tb = lidar_tile_grid_bounds(t) if t.is_2024 else None
        if tb is None or box(*tb).intersects(geom):
            keep.append(t)
    keep.sort(key=lambda t: t.url)
    out_dir = out_dir or data_dir("raw/laz")
    paths = []
    for i, t in enumerate(keep, 1):
        log.info("LiDAR tile %d/%d %s", i, len(keep), t.url.rsplit("/", 1)[-1])
        paths.append(download(t.url, out_dir / t.url.rsplit("/", 1)[-1]))
    return paths, label, keep


# ----------------------------------------------------------------------------- EPT
def ept_node_bounds(cube, key: str):
    """Bounds of an EPT octree node ``D-X-Y-Z`` within the root cube."""
    d, x, y, z = (int(v) for v in key.split("-"))
    xmin, ymin, zmin, xmax, ymax, zmax = cube
    step = (xmax - xmin) / 2 ** d, (ymax - ymin) / 2 ** d, (zmax - zmin) / 2 ** d
    return (xmin + x * step[0], ymin + y * step[1], zmin + z * step[2],
            xmin + (x + 1) * step[0], ymin + (y + 1) * step[1], zmin + (z + 1) * step[2])


def ept_children(key: str):
    d, x, y, z = (int(v) for v in key.split("-"))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                yield f"{d + 1}-{2 * x + dx}-{2 * y + dy}-{2 * z + dz}"


def ept_select_nodes(hierarchy: dict, cube, bbox_xy, max_depth: int = 30) -> list[str]:
    """Node keys (with points) whose XY extent intersects ``bbox_xy`` (EPT native CRS)."""
    out, stack = [], ["0-0-0-0"]
    while stack:
        k = stack.pop()
        if k not in hierarchy:
            continue
        b = ept_node_bounds(cube, k)
        if b[3] < bbox_xy[0] or b[0] > bbox_xy[2] or b[4] < bbox_xy[1] or b[1] > bbox_xy[3]:
            continue
        if hierarchy[k] != 0:
            out.append(k)
        if int(k.split("-")[0]) < max_depth:
            stack.extend(ept_children(k))
    return sorted(out)


def fetch_ept(ept_url: str, bbox_native, out_dir: Path, allow_old_lidar: bool = False):
    """Download the EPT nodes over a bbox (in the EPT's native CRS).  Old data only."""
    if not allow_old_lidar:
        raise OldLidarError(f"{ept_url} is a pre-2024 collection; pass allow_old_lidar=True")
    base = ept_url.rsplit("/", 1)[0]
    info = get(ept_url, expect="json")
    hierarchy: dict = {}

    def load(key):
        h = get(f"{base}/ept-hierarchy/{key}.json", expect="json")
        for k, v in h.items():
            if v == -1:
                load(k)
            else:
                hierarchy[k] = v

    load("0-0-0-0")
    keys = ept_select_nodes(hierarchy, info["bounds"], bbox_native)
    return [download(f"{base}/ept-data/{k}.laz", Path(out_dir) / f"{k}.laz") for k in keys], info


# ---------------------------------------------------------------------------- Socrata
def socrata(dataset: str, select, where: str | None = None, order: str | None = None,
            page: int = 5000) -> list[dict]:
    cols = list(select)
    bad = [c for c in cols if c.lower() in FORBIDDEN_COLUMNS]
    if bad:
        raise ValueError(f"refusing to request owner/sale fields: {bad}")
    rows, offset = [], 0
    while True:
        params = {"$select": ",".join(cols), "$limit": page, "$offset": offset}
        if where:
            params["$where"] = where
        params["$order"] = order or ":id"
        d = get(SOCRATA.format(dataset=dataset), params, expect="json")
        rows.extend(d)
        if len(d) < page:
            return rows
        offset += page


def fetch_permits(bbox_ll, since: str | None = None, cache: str = "permits.parquet"):
    import pandas as pd

    path = data_dir("raw") / cache
    if path.exists():
        return pd.read_parquet(path)
    xmin, ymin, xmax, ymax = bbox_ll
    where = f"within_box(location, {ymax}, {xmin}, {ymin}, {xmax})"
    if since:
        where += f" AND (issue_date >= '{since}' OR application_date >= '{since}')"
    df = pd.DataFrame(socrata(PERMITS_DATASET, PERMIT_COLUMNS, where))
    for c in PERMIT_COLUMNS:
        if c not in df:
            df[c] = None
    for c in ("application_date", "issue_date", "finaled_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df.to_parquet(path)
    return df


def fetch_assessment(gpins, dataset: str = ASSESSMENT_FY27_DATASET, cache: str = "assessment_fy27.parquet"):
    """Address / use / year-built for the given GPINs (never owner fields)."""
    import pandas as pd

    path = data_dir("raw") / cache
    if path.exists():
        return pd.read_parquet(path)
    gpins = sorted({str(g) for g in gpins if g})
    rows = []
    for i in range(0, len(gpins), 200):
        chunk = ",".join(f"'{g}'" for g in gpins[i:i + 200])
        rows.extend(socrata(dataset, ASSESSMENT_COLUMNS, f"gpin in ({chunk})"))
    df = pd.DataFrame(rows, columns=list(ASSESSMENT_COLUMNS))
    assert not set(df.columns) & set(FORBIDDEN_COLUMNS)
    df["address"] = (
        df[["property_street_number", "property_street_direction", "property_street_name",
            "property_street_type", "property_street_suffix"]]
        .fillna("").astype(str).agg(" ".join, axis=1).str.split().str.join(" ")
    )
    df["improvement_year_built"] = pd.to_numeric(df["improvement_year_built"], errors="coerce")
    df.to_parquet(path)
    return df


# ------------------------------------------------------------------------------ AOI
def fetch_aoi(cache: str = "aoi.geojson"):
    """The Larchmont and Edgewater civic-league polygon (name + geometry only)."""
    from .aoi import LARCHMONT_LEAGUE_URL, LARCHMONT_LEAGUE_WHERE

    g = arcgis_query(LARCHMONT_LEAGUE_URL, where=LARCHMONT_LEAGUE_WHERE, out_fields="LEAGUE",
                     cache=cache)
    if g.empty:
        raise FetchError("Larchmont civic league polygon not found")
    return g


def footprint_layer_date() -> str:
    """Creation date from the HRGeo footprint layer's ArcGIS metadata (YYYY-MM-DD)."""
    import re

    r = get(f"{FOOTPRINTS_URL}/metadata")
    m = re.search(r"<CreaDate>(\d{8})", r.text)
    if not m:
        raise FetchError("footprint metadata has no CreaDate")
    s = m.group(1)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def write_manifest(entries: dict, path: Path | None = None) -> Path:
    path = path or data_dir("raw") / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(entries)
    path.write_text(json.dumps(old, indent=2, default=_json_default))
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)
