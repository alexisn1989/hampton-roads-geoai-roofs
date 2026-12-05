import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from hrroofs.aoi import CRS, Grid, aoi_grids, area_sqft, check_crs, check_raster_on_grid
from hrroofs.lidar import upsample, write_raster


def test_aoi_grids_nest():
    g1, g3 = aoi_grids()
    assert g1.res == 1.0 and g3.res == 3.0
    assert g1.bounds == g3.bounds
    assert g1.is_aligned_with(g3)
    assert g1.crs == CRS == "EPSG:2284"
    assert g1.xmin % 12 == 0 and g1.ymax % 12 == 0


def test_every_written_raster_shares_grid(tmp_path, grid3, grid1):
    a3 = np.random.default_rng(1).random(grid3.shape).astype("float32")
    p3 = write_raster(tmp_path / "ndsm_3ft.tif", a3, grid3)
    p1 = write_raster(tmp_path / "ndsm_1ft.tif", upsample(a3, 3), grid1)
    rgb = write_raster(tmp_path / "rgb.tif", np.zeros((3, *grid1.shape), "uint8"), grid1)
    for p in (p3, p1, rgb):
        check_raster_on_grid(p, grid1)
    import rasterio

    with rasterio.open(p3) as s3, rasterio.open(p1) as s1:
        assert s3.bounds == s1.bounds
        assert s3.crs.to_epsg() == s1.crs.to_epsg() == 2284
        # 1 ft pixel (5, 5) lies in 3 ft cell (1, 1)
        assert s1.read(1)[5, 5] == s3.read(1)[1, 1]


def test_misaligned_raster_rejected(tmp_path):
    g = Grid(12124000.5, 3491100.0, 10, 10, 1.0)
    p = write_raster(tmp_path / "bad.tif", np.zeros(g.shape, "float32"), g)
    with pytest.raises(ValueError):
        check_raster_on_grid(p)


def test_area_in_sqft():
    g = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 50)], crs=CRS)
    assert area_sqft(g).iloc[0] == pytest.approx(5000.0)
    with pytest.raises(ValueError):
        area_sqft(g.to_crs(3857))
    with pytest.raises(ValueError):
        check_crs(gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)]))


def test_cell_index_out_of_grid(grid3):
    r, c = grid3.cell_index(np.array([0.0, grid3.xmin + 1]), np.array([0.0, grid3.ymax - 1]))
    assert (r[0], c[0]) == (-1, -1) and (r[1], c[1]) == (0, 0)
