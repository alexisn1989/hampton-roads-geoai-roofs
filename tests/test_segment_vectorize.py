import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from hrroofs.aoi import CRS
from hrroofs.lidar import write_raster
from hrroofs.segment import (
    TileSegmenter,
    Window,
    box_prompts,
    clip_to_box,
    footprint_boxes,
    inner_edges,
    lidar_seed_prompts,
    segment_raster,
    tile_windows,
    touches_inner_edge,
    window_transform,
)
from hrroofs.vectorize import mask_to_polygons, nms


def test_tile_windows_cover_with_overlap():
    w = tile_windows(2000, 1500, 1024, 256)
    starts_c = sorted({x.col for x in w})
    starts_r = sorted({x.row for x in w})
    assert starts_c == [0, 488, 976] and starts_r == [0, 476]
    cov = np.zeros((1500, 2000), int)
    for x in w:
        assert x.width == 1024 and x.height == 1024
        cov[x.row:x.row + x.height, x.col:x.col + x.width] += 1
    assert cov.min() >= 1
    # neighbouring windows overlap by >= 256 px
    assert all(b - a <= 768 for a, b in zip(starts_c, starts_c[1:], strict=False))
    assert [x.col for x in tile_windows(1792, 1024)] == [0, 768]


def test_vectorize_round_trip():
    t = from_origin(12124000, 3491000, 1.0, 1.0)
    m = np.zeros((100, 100), bool)
    m[10:40, 20:70] = True  # 30 x 50 ft
    polys = mask_to_polygons(m, t, simplify_ft=0.5, min_area_sqft=10)
    assert len(polys) == 1
    p = polys[0]
    assert p.area == pytest.approx(1500.0)
    assert p.bounds == pytest.approx((12124020, 3491000 - 40, 12124070, 3491000 - 10))
    # rasterize back
    from hrroofs.aoi import Grid
    from hrroofs.fusion import rasterize_mask

    back = rasterize_mask([p], Grid(12124000, 3491000, 100, 100, 1.0))
    assert np.array_equal(back, m)


def test_min_area_filter():
    t = from_origin(0, 100, 1, 1)
    m = np.zeros((100, 100), bool)
    m[0:3, 0:3] = True
    assert mask_to_polygons(m, t, min_area_sqft=20) == []


def test_nms_iou_and_containment():
    g = gpd.GeoDataFrame({"label": ["roof"] * 4, "score": [0.9, 0.8, 0.7, 0.95]},
                         geometry=[box(0, 0, 10, 10), box(1, 0, 11, 10),  # IoU 0.82
                                   box(2, 2, 5, 5),                      # contained
                                   box(50, 50, 60, 60)], crs=CRS)
    out = nms(g)
    assert sorted(out["score"]) == [0.9, 0.95]
    # different labels are never suppressed against each other
    g2 = g.copy()
    g2.loc[1, "label"] = "tree"
    assert len(nms(g2)) == 3


def test_inner_edge_drop():
    win = Window(0, 768, 1024, 1024)
    e = inner_edges(win, 2000, 1024)
    assert e == {"top": False, "left": True, "bottom": False, "right": True}
    m = np.zeros((1024, 1024), bool)
    m[0:10, 100:200] = True  # touches the outer top edge only -> kept
    assert not touches_inner_edge(m, e)
    m[:, 0] = True
    assert touches_inner_edge(m, e)


class TruthSegmenter(TileSegmenter):
    """Returns the true roof masks visible in each tile (cropped at tile borders),
    like SAM would for a roof cut by the tile edge."""

    def __init__(self, objects, shape, windows_iter):
        self.objects = objects  # list of (row0, row1, col0, col1)
        self.shape = shape
        self.windows = iter(windows_iter)

    def segment(self, rgb, boxes, prompts):
        win = next(self.windows)
        out = []
        for i, (r0, r1, c0, c1) in enumerate(self.objects):
            full = np.zeros(self.shape, bool)
            full[r0:r1, c0:c1] = True
            sub = full[win.row:win.row + win.height, win.col:win.col + win.width]
            if sub.any():
                out.append(("roof", sub, 0.9 - 0.01 * i, "text"))
        return out


def test_tile_seam_roof_is_one_polygon(tmp_path):
    W, H = 1792, 1024
    t = from_origin(12124000, 3491000, 1.0, 1.0)
    # roof straddling the seam: tile 1 covers cols 0-1023, tile 2 covers 768-1791
    objects = [(400, 460, 990, 1060),   # 70 x 60 ft across the col 1023 / 768 seams
               (100, 140, 100, 150)]    # an ordinary roof in tile 1 only
    from hrroofs.aoi import Grid

    g = Grid(12124000, 3491000, W, H, 1.0)
    img = write_raster(tmp_path / "img.tif", np.full((3, H, W), 128, "uint8"), g)
    wins = tile_windows(W, H, 1024, 256)
    assert len(wins) == 2
    seg = TruthSegmenter(objects, (H, W), wins)
    out = segment_raster(img, seg, tmp_path / "out", windows=wins)
    roofs = out[out["label"] == "roof"]
    assert len(roofs) == 2
    seam = roofs[roofs.intersects(box(12124000 + 990, 3491000 - 460, 12124000 + 1060, 3491000 - 400))]
    assert len(seam) == 1
    assert seam.geometry.iloc[0].area == pytest.approx(70 * 60)  # zero area delta
    assert t.a == 1.0


def test_footprint_boxes_only_whole_footprints():
    t = from_origin(1000, 2000, 1.0, 1.0)
    fp = gpd.GeoDataFrame(geometry=[box(1100, 1800, 1140, 1830), box(990, 1900, 1010, 1950)], crs=CRS)
    tt = window_transform(Window(0, 0, 1024, 1024), t)
    b, ids = footprint_boxes(fp, tt, 1024, 1024, pad_ft=4)
    assert ids == [0]
    assert b[0] == pytest.approx([96, 166, 144, 204])


def test_clip_mask_to_prompt_box():
    m = np.ones((50, 50), bool)
    c = clip_to_box(m, (10.2, 5.0, 20.0, 15.7), margin_px=2)
    assert c.sum() == 15 * 14  # rows 3..17 (floor 5 - 2, ceil 15.7 + 2), cols 8..21
    assert not c[0].any() and not c[:, 30:].any()


def test_lidar_seed_prompts_only_uncovered_pieces():
    fp = gpd.GeoDataFrame(geometry=[box(0, 0, 40, 40)], crs=CRS)
    lidar = gpd.GeoDataFrame(geometry=[box(-1, -1, 41, 41),          # house + eave strip only
                                       box(0, 0, 70, 40),            # house + 30 ft addition
                                       box(200, 200, 220, 230)], crs=CRS)  # garage not in footprints
    seeds = lidar_seed_prompts(lidar, fp)
    assert sorted(round(a) for a in seeds.area) == [600, 1200]
    bp = box_prompts(fp, seeds)
    assert bp["prompt"].tolist() == ["footprint", "lidar", "lidar"]


class EchoBoxSegmenter(TileSegmenter):
    """Returns the box itself as a mask, tagged like the SAM segmenters do."""

    def segment(self, rgb, boxes, prompts):
        out = []
        for i, (c0, r0, c1, r1) in enumerate(boxes):
            m = np.zeros(rgb.shape[:2], bool)
            m[int(r0):int(r1), int(c0):int(c1)] = True
            out.append(("roof", m, 0.9, f"box:{i}"))
        return out


def test_box_sources_carried_to_polygons(tmp_path):
    from hrroofs.aoi import Grid

    W = H = 512
    g = Grid(12124000, 3491000, W, H, 1.0)
    img = write_raster(tmp_path / "img.tif", np.full((3, H, W), 128, "uint8"), g)
    fp = gpd.GeoDataFrame(geometry=[box(12124050, 3490900, 12124090, 3490940)], crs=CRS)
    seeds = gpd.GeoDataFrame({"prompt": ["lidar"]}, geometry=[box(12124300, 3490700, 12124330, 3490730)], crs=CRS)
    out = segment_raster(img, EchoBoxSegmenter(), tmp_path / "o", footprints=box_prompts(fp, seeds),
                         windows=tile_windows(W, H))
    assert sorted(out["source"]) == ["footprint_box", "lidar_box"]
