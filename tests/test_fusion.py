import datetime as dt

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hrroofs.aoi import CRS, Grid
from hrroofs.fusion import (
    TIER_NO_PERMIT,
    TIER_PERMIT,
    TIER_UNVERIFIED,
    Rasters,
    canopy_overhang,
    footprint_delta,
    impervious_by_parcel,
    lidar_building_polygons,
    overhang_by_parcel,
)

X0, Y1 = 12124000.0, 3491200.0
G = Grid(X0, Y1, 200, 200, 1.0)


def bx(c0, r0, c1, r1):
    """Box in pixel coordinates of G (col/row) -> EPSG:2284 polygon."""
    return box(X0 + c0, Y1 - r1, X0 + c1, Y1 - r0)


def base_rasters():
    chm = np.zeros(G.shape, np.float32)
    mr = np.zeros(G.shape, np.float32)
    return chm, mr


def test_overhang_known_tree_over_known_roof():
    chm, mr = base_rasters()
    chm[50:100, 50:100] = 20.0           # 50 x 50 ft roof, 20 ft
    chm[50:60, 50:100] = 35.0            # tree crown over the top 10 rows: 20% of roof
    mr[50:60, 50:100] = 0.6
    chm[120:130, 120:130] = 40.0         # a tree away from the roof
    mr[120:130, 120:130] = 0.6
    tree = np.zeros(G.shape, bool)
    tree[45:62, 40:110] = True           # LangSAM tree mask (wider than the crown)
    tree[115:135, 115:135] = True
    ndvi = np.full(G.shape, -0.1, np.float32)
    ndvi[50:65, 50:100] = 0.5            # leaf-on: denser crown, 30% of roof
    roofs = gpd.GeoDataFrame({"bid": [1]}, geometry=[bx(50, 50, 100, 100)], crs=CRS)
    r = Rasters(G, chm, mr, tree_mask=tree, ndvi=ndvi)
    out = canopy_overhang(roofs, r)
    assert out["roof_ht_ft"].iloc[0] == pytest.approx(20.0)
    assert out["overhang_leafoff_pct"].iloc[0] == pytest.approx(20.0)
    assert out["overhang_leafon_pct"].iloc[0] == pytest.approx(30.0)
    # a tall chimney (single return) is not overhang; a tree without the SAM tree
    # mask is not counted
    chm[70:72, 70:72] = 30.0
    r2 = Rasters(G, chm, mr, tree_mask=np.zeros(G.shape, bool), ndvi=ndvi)
    assert canopy_overhang(roofs, r2)["overhang_leafoff_pct"].iloc[0] == 0.0
    # without a LangSAM tree mask the LiDAR rule alone applies
    r3 = Rasters(G, chm, mr)
    o3 = canopy_overhang(roofs, r3)
    assert o3["overhang_leafoff_pct"].iloc[0] == pytest.approx(20.0)
    assert not o3["tree_mask_used"].iloc[0]


def test_overhang_by_parcel_weighting():
    chm, mr = base_rasters()
    chm[0:100, 0:100] = 15
    chm[0:10, 0:100] = 30
    mr[0:10, 0:100] = 0.8
    roofs = gpd.GeoDataFrame(geometry=[bx(0, 0, 100, 50), bx(0, 50, 100, 100)], crs=CRS)
    parcels = gpd.GeoDataFrame({"GPIN": ["A"]}, geometry=[bx(0, 0, 150, 150)], crs=CRS)
    o = canopy_overhang(roofs, Rasters(G, chm, mr))
    p = overhang_by_parcel(o, parcels)
    assert p["overhang_leafoff_pct"].iloc[0] == pytest.approx(10.0)
    assert p["roof_sqft"].iloc[0] == pytest.approx(10000)


def _delta_setup():
    chm, mr = base_rasters()
    chm[20:60, 20:60] = 18                 # house 40x40 in footprint
    chm[20:60, 60:80] = 12                 # tall addition 20x40 = 800 sqft (not in footprint)
    chm[100:108, 20:30] = 12               # tall shed 8x10 = 80 sqft (< 100 sqft)
    chm[120:160, 100:110] = 3              # low 10x40 = 400 sqft patio roof (height fails)
    chm[20:60, 140:160] = 25               # tree 20x40 (multi-return)
    mr[20:60, 140:160] = 0.7
    fp = gpd.GeoDataFrame(geometry=[bx(20, 20, 60, 60)], crs=CRS)
    roofs = gpd.GeoDataFrame({"source": "sam"}, index=range(4), geometry=[
        bx(20, 20, 80, 60), bx(20, 100, 30, 108), bx(100, 120, 110, 160), bx(140, 20, 160, 60)], crs=CRS)
    parcels = gpd.GeoDataFrame({"GPIN": ["P1", "P2"]},
                               geometry=[bx(0, 0, 100, 200), bx(100, 0, 200, 200)], crs=CRS)
    return Rasters(G, chm, mr), fp, roofs, parcels


def test_delta_area_height_thresholds():
    r, fp, roofs, parcels = _delta_setup()
    d = footprint_delta(roofs, fp, parcels, None, r, lidar_date="2024-02-01",
                        imagery_date="2024-01-01", footprint_date="2023-01-01")
    # LiDAR newer than imagery -> failing pieces are dropped, not "unverified"
    assert len(d) == 1
    assert d["area_sqft"].iloc[0] == pytest.approx(800)
    assert d["GPIN"].iloc[0] == "P1"
    assert d["tier"].iloc[0] == TIER_NO_PERMIT
    assert d["ndsm_med_ft"].iloc[0] == pytest.approx(12)
    assert d["kind"].iloc[0] == "attached to footprint"
    assert "owner" not in d.columns


def test_delta_kind_missing_building():
    chm, mr = base_rasters()
    chm[100:140, 100:140] = 20            # a whole house with no footprint
    fp = gpd.GeoDataFrame(geometry=[bx(10, 10, 30, 30)], crs=CRS)
    roofs = gpd.GeoDataFrame({"source": ["sam"]}, geometry=[bx(100, 100, 140, 140)], crs=CRS)
    parcels = gpd.GeoDataFrame({"GPIN": ["P1"]}, geometry=[bx(0, 0, 200, 200)], crs=CRS)
    d = footprint_delta(roofs, fp, parcels, None, Rasters(G, chm, mr), lidar_date="2024-02-01",
                        imagery_date="2024-01-01", footprint_date="2023-01-01")
    assert len(d) == 1 and d["kind"].iloc[0] == "not in footprint layer"
    assert d["area_sqft"].iloc[0] == pytest.approx(1600)
    # a small shed footprint touching the missing house does not make it an "addition"
    shed = gpd.GeoDataFrame(geometry=[bx(10, 10, 30, 30), bx(140, 110, 150, 120)], crs=CRS)
    d2 = footprint_delta(roofs, shed, parcels, None, Rasters(G, chm, mr), lidar_date="2024-02-01",
                         imagery_date="2024-01-01", footprint_date="2023-01-01")
    assert d2["kind"].iloc[0] == "not in footprint layer"


def test_delta_height_unverified_when_lidar_older():
    r, fp, roofs, parcels = _delta_setup()
    d = footprint_delta(roofs, fp, parcels, None, r, lidar_date=dt.date(2024, 2, 1),
                        imagery_date=dt.date(2025, 3, 1), footprint_date="2023-01-01")
    tiers = sorted(zip(d["area_sqft"].round(), d["tier"], strict=True))
    # 800 sqft tall addition verified; 400 sqft low patio roof may postdate the LiDAR;
    # the tree piece (LiDAR saw vegetation there) and the 80 sqft shed are dropped
    assert tiers == [(400, TIER_UNVERIFIED), (800, TIER_NO_PERMIT)]
    assert not d.set_index("tier").loc[TIER_UNVERIFIED, "height_verified"]


def test_delta_permit_window():
    r, fp, roofs, parcels = _delta_setup()
    permits = pd.DataFrame({
        "gpin": ["P1", "P1", "P2"], "permit_number": ["B-OLD", "B-NEW", "B-X"],
        "type": ["Building", "Building", "Building"],
        "work_type": ["Addition - Increase Square Footage/Interior Expansion"] * 2 + ["New"],
        "issue_date": pd.to_datetime(["2022-06-01", "2024-03-01", "2024-03-01"]),
        "application_date": pd.to_datetime([None, None, None]),
    })
    d = footprint_delta(roofs, fp, parcels, permits, r, lidar_date="2024-02-01",
                        imagery_date="2024-01-01", footprint_date="2023-01-01")
    assert d["tier"].iloc[0] == TIER_PERMIT
    assert d["permit_numbers"].iloc[0] == "B-NEW"   # B-OLD predates the footprint layer
    # permit before the footprint date only -> no permit on record
    d2 = footprint_delta(roofs, fp, parcels, permits.iloc[[0]], r, lidar_date="2024-02-01",
                         imagery_date="2024-01-01", footprint_date="2023-01-01")
    assert d2["tier"].iloc[0] == TIER_NO_PERMIT
    # a reroof permit does not count
    p3 = permits.iloc[[1]].assign(work_type="Reroof/Solar Panels")
    d3 = footprint_delta(roofs, fp, parcels, p3, r, lidar_date="2024-02-01",
                         imagery_date="2024-01-01", footprint_date="2023-01-01")
    assert d3["tier"].iloc[0] == TIER_NO_PERMIT


def test_delta_registration_sliver_removed():
    chm, mr = base_rasters()
    chm[20:60, 20:62] = 18
    fp = gpd.GeoDataFrame(geometry=[bx(20, 20, 60, 60)], crs=CRS)
    # AI roof offset by 1.5 ft: a 1.5 x 40 ft sliver = 60 sqft... make it 3 ft x 80 ft
    roofs = gpd.GeoDataFrame({"source": ["sam"]}, geometry=[bx(20, 20, 61.5, 60)], crs=CRS)
    parcels = gpd.GeoDataFrame({"GPIN": ["P1"]}, geometry=[bx(0, 0, 200, 200)], crs=CRS)
    d = footprint_delta(roofs, fp, parcels, None, Rasters(G, chm, mr), lidar_date="2024-02-01",
                        imagery_date="2025-01-01", footprint_date="2023-01-01")
    assert len(d) == 0


def test_impervious_accounting():
    parcels = gpd.GeoDataFrame({"GPIN": ["A", "B"]},
                               geometry=[bx(0, 0, 100, 100), bx(100, 0, 200, 100)], crs=CRS)
    roofs = gpd.GeoDataFrame(geometry=[bx(10, 10, 50, 50)], crs=CRS)          # 1600 in A
    drive = gpd.GeoDataFrame(geometry=[bx(40, 40, 60, 100), bx(90, 0, 110, 10)], crs=CRS)
    pools = gpd.GeoDataFrame(geometry=[bx(150, 50, 170, 60)], crs=CRS)        # 200 in B
    out = impervious_by_parcel(parcels, roofs, drive, pools, pools).set_index("GPIN")
    # A: roof 1600 + drive (20x60=1200, minus 10x10 overlap with roof) + strip 10x10
    assert out.loc["A", "impervious_sqft"] == pytest.approx(1600 + 1200 - 100 + 100)
    assert out.loc["A", "impervious_ratio"] == pytest.approx(2800 / 10000)
    assert out.loc["B", "impervious_sqft"] == pytest.approx(100 + 200)
    assert out.loc["B", "pool_sqft"] == pytest.approx(200)
    assert out.loc["A", "pool_sqft"] == 0
    assert out["parcel_sqft"].sum() == pytest.approx(20000)


def test_lidar_building_baseline():
    g3 = Grid(X0, Y1, 40, 40, 3.0)
    share = np.zeros(g3.shape)
    ndsm = np.zeros(g3.shape)
    share[5:15, 5:15] = 1
    ndsm[5:15, 5:15] = 20
    share[30, 30] = 1      # single noisy cell: removed by opening
    ndsm[30, 30] = 20
    b = lidar_building_polygons(share, ndsm, g3)
    assert len(b) == 1 and b["lidar_mode"].iloc[0] == "class6"
    assert b.geometry.iloc[0].area == pytest.approx(900)


def test_lidar_building_baseline_without_class6():
    g3 = Grid(X0, Y1, 40, 40, 3.0)
    ndsm = np.zeros(g3.shape)
    mr = np.zeros(g3.shape)
    ndsm[5:15, 5:15] = 20                  # roof: single return, planar
    mr[5, 5:15] = 0.4                      # mixed-return edge row is grown back
    ndsm[20:30, 20:30] = 40                # leaf-off tree: multi-return
    mr[20:30, 20:30] = 0.7
    rough = np.zeros(g3.shape)
    ndsm[30:38, 2:10] = 35                 # evergreen crown: single return but rough
    rough[30:38, 2:10] = 12
    b = lidar_building_polygons(np.zeros(g3.shape), ndsm, g3, multi_return=mr, rough=rough)
    assert len(b) == 1 and b["lidar_mode"].iloc[0] == "ndsm"
    assert b.geometry.iloc[0].area == pytest.approx(900)


def test_delta_leafoff_ndvi_veto():
    r, fp, roofs, parcels = _delta_setup()
    ndvi = np.zeros(G.shape, np.float32)
    ndvi[20:60, 60:80] = 0.6               # the "addition" is actually an evergreen crown
    r.ndvi_leafoff = ndvi
    kw = dict(lidar_date="2024-02-01", imagery_date="2024-01-01", footprint_date="2023-01-01")
    assert len(footprint_delta(roofs, fp, parcels, None, r, **kw)) == 1          # no veto set
    assert len(footprint_delta(roofs, fp, parcels, None, r, ndvi_leafoff_max=0.3, **kw)) == 0
