"""Study area, the single project CRS, and the shared raster grids.

Everything in this project is in EPSG:2284 (NAD83 / Virginia South, US survey feet).
Imagery-aligned rasters use a 1 ft grid; LiDAR products use a 3 ft grid whose cells
nest exactly onto the 1 ft grid (same origin, 3x the cell size).  Only NAIP and the
LiDAR points are reprojected, once, on ingest.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CRS = "EPSG:2284"
CRS_EPSG = 2284
# Grid origin: every raster edge sits on a multiple of GRID_SNAP feet from this point,
# so the 1 ft and 3 ft grids share edges.  (0, 0) in EPSG:2284 is the false origin.
GRID_ORIGIN = (0.0, 0.0)
GRID_SNAP = 12.0  # bounds snap to 12 ft so both 1 ft and 3 ft grids divide them
IMAGE_RES = 1.0  # ft
LIDAR_RES = 3.0  # ft
SQFT_PER_SQM = 10.763910416709722
US_FT_TO_M = 1200.0 / 3937.0

# Larchmont and Edgewater civic league polygon (Norfolk OpenData, Neighborhoods group,
# layer 0, OBJECTID 62).  Bounds below are a fallback when the polygon is not cached.
LARCHMONT_LEAGUE_URL = (
    "https://gisshare.norfolk.gov/pubserver/rest/services/OpenData/"
    "Neighborhoods_Group_OpenData/MapServer/0"
)
LARCHMONT_LEAGUE_WHERE = "LEAGUE = 'Larchmont and Edgewater'"
LARCHMONT_BOUNDS = (12120960.0, 3489607.0, 12128470.0, 3496277.0)

DATA_DIR = Path("data")


def data_dir(sub: str = "") -> Path:
    """Return (and create) a subdirectory of the gitignored data/ cache."""
    p = DATA_DIR / sub if sub else DATA_DIR
    p.mkdir(parents=True, exist_ok=True)
    return p


def snap_bounds(bounds, snap: float = GRID_SNAP, origin=GRID_ORIGIN):
    """Snap (xmin, ymin, xmax, ymax) outward to multiples of ``snap`` from ``origin``."""
    xmin, ymin, xmax, ymax = bounds
    ox, oy = origin
    return (
        ox + math.floor((xmin - ox) / snap) * snap,
        oy + math.floor((ymin - oy) / snap) * snap,
        ox + math.ceil((xmax - ox) / snap) * snap,
        oy + math.ceil((ymax - oy) / snap) * snap,
    )


@dataclass(frozen=True)
class Grid:
    """A north-up raster grid in EPSG:2284."""

    xmin: float
    ymax: float
    width: int
    height: int
    res: float
    crs: str = CRS

    @classmethod
    def from_bounds(cls, bounds, res: float, snap: float = GRID_SNAP) -> Grid:
        xmin, ymin, xmax, ymax = snap_bounds(bounds, snap)
        width = int(round((xmax - xmin) / res))
        height = int(round((ymax - ymin) / res))
        return cls(xmin, ymax, width, height, res)

    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.xmin, self.ymax, self.res, self.res)

    @property
    def bounds(self):
        return (
            self.xmin,
            self.ymax - self.height * self.res,
            self.xmin + self.width * self.res,
            self.ymax,
        )

    @property
    def shape(self):
        return (self.height, self.width)

    def coarsen(self, factor: int) -> Grid:
        if self.width % factor or self.height % factor:
            raise ValueError("grid size not divisible by factor")
        return Grid(self.xmin, self.ymax, self.width // factor, self.height // factor,
                    self.res * factor, self.crs)

    def refine(self, factor: int) -> Grid:
        return Grid(self.xmin, self.ymax, self.width * factor, self.height * factor,
                    self.res / factor, self.crs)

    def cell_index(self, x, y):
        """Row/col of points; out-of-grid points get -1."""
        col = np.floor((np.asarray(x) - self.xmin) / self.res).astype(np.int64)
        row = np.floor((self.ymax - np.asarray(y)) / self.res).astype(np.int64)
        bad = (col < 0) | (col >= self.width) | (row < 0) | (row >= self.height)
        col[bad] = -1
        row[bad] = -1
        return row, col

    def is_aligned_with(self, other: Grid) -> bool:
        """True when the two grids share an origin lattice (edges coincide)."""
        fine = min(self.res, other.res)
        return (
            self.crs == other.crs
            and abs((self.xmin - other.xmin) / fine - round((self.xmin - other.xmin) / fine)) < 1e-6
            and abs((self.ymax - other.ymax) / fine - round((self.ymax - other.ymax) / fine)) < 1e-6
            and abs(max(self.res, other.res) / fine - round(max(self.res, other.res) / fine)) < 1e-9
        )

    def to_json(self) -> str:
        return json.dumps(self.__dict__)


def aoi_grids(bounds=LARCHMONT_BOUNDS):
    """The project's 1 ft imagery grid and nested 3 ft LiDAR grid."""
    g1 = Grid.from_bounds(bounds, IMAGE_RES)
    return g1, g1.coarsen(int(LIDAR_RES / IMAGE_RES))


def load_aoi(path: str | Path | None = None):
    """Load the AOI polygon (GeoDataFrame, EPSG:2284) from the cache written by fetch."""
    import geopandas as gpd
    from shapely.geometry import box

    path = Path(path) if path else DATA_DIR / "raw" / "aoi.geojson"
    if path.exists():
        g = gpd.read_file(path)
        return g.to_crs(CRS) if g.crs else g.set_crs(CRS)
    return gpd.GeoDataFrame({"name": ["Larchmont (bbox fallback)"]},
                            geometry=[box(*LARCHMONT_BOUNDS)], crs=CRS)


def check_crs(gdf_or_crs) -> None:
    """Raise unless the object is in the project CRS."""
    from pyproj import CRS as PCRS

    crs = getattr(gdf_or_crs, "crs", gdf_or_crs)
    if crs is None or PCRS.from_user_input(crs).to_epsg() != CRS_EPSG:
        raise ValueError(f"expected {CRS}, got {crs}")


def area_sqft(gdf):
    """Polygon areas in square US survey feet (asserts the CRS first)."""
    check_crs(gdf)
    return gdf.geometry.area


def check_raster_on_grid(path, grid: Grid | None = None) -> None:
    """Assert a written raster is EPSG:2284 and lies on the project lattice."""
    import rasterio

    with rasterio.open(path) as src:
        check_crs(src.crs)
        t = src.transform
        if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
            raise ValueError(f"{path}: rotated transform")
        res = t.a
        g = Grid(t.c, t.f, src.width, src.height, res)
        ref = grid or Grid(GRID_ORIGIN[0], GRID_ORIGIN[1], 1, 1, IMAGE_RES)
        if not g.is_aligned_with(ref):
            raise ValueError(f"{path}: grid {g} not aligned with {ref}")
