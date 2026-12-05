"""Offline tests of the fetch helpers (no network)."""

import pytest

from hrroofs.fetch import (
    LidarTile,
    OldLidarError,
    ept_node_bounds,
    ept_select_nodes,
    lidar_tile_grid_bounds,
    select_lidar_tiles,
    socrata,
)

NEW = LidarTile("t", "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/"
                "VA_HamptonRoads_B23/VA_HamptonRoads_1_B23/LAZ/USGS_LPC_VA_HamptonRoads_B23_121250_34900.laz",
                1, "2026-03-17")
OLD = LidarTile("o", "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/"
                "Norfolk_VA_LiDAR/VA_Norfolk_2013/LAZ/USGS_LPC_Norfolk_VA_LiDAR_18SUF825815.laz",
                1, "2015-06-01")


def test_selects_2024_project():
    tiles, label = select_lidar_tiles([OLD, NEW])
    assert tiles == [NEW] and "VA_HamptonRoads_B23" in label


def test_old_only_fails_loudly():
    with pytest.raises(OldLidarError, match="allow-old-lidar"):
        select_lidar_tiles([OLD])
    tiles, label = select_lidar_tiles([OLD], allow_old=True)
    assert tiles == [OLD] and label.startswith("OLD LIDAR")


def test_tile_name_bounds():
    assert lidar_tile_grid_bounds(NEW) == (12125000.0, 3490000.0, 12127500.0, 3492500.0)


def test_ept_octree_selection():
    cube = (0, 0, 0, 100, 100, 100)
    assert ept_node_bounds(cube, "1-1-0-0") == (50, 0, 0, 100, 50, 50)
    h = {"0-0-0-0": 10, "1-0-0-0": 5, "1-1-1-0": 7, "2-0-0-0": 3}
    assert ept_select_nodes(h, cube, (0, 0, 20, 20)) == ["0-0-0-0", "1-0-0-0", "2-0-0-0"]


def test_socrata_refuses_owner_fields():
    with pytest.raises(ValueError):
        socrata("qva7-tzrf", ["gpin", "owner"])
