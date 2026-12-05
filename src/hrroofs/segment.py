"""Tiled Segment Anything over the 1 ft orthoimage.

* LangSAM (GroundingDINO + SAM via segment-geospatial) text prompts:
  "roof", "driveway", "swimming pool", "tree"
* SAM box prompts seeded from the HRGeo footprints (one box per footprint, padded)
* 1024 x 1024 tiles with 256 px overlap on the 1 ft grid; masks touching an inner tile
  edge are dropped (the neighbouring tile sees that object whole); polygons are
  de-duplicated across tiles with NMS (IoU > 0.5 or containment > 0.8, higher score wins)
* each finished tile is checkpointed, so a Colab disconnect resumes where it stopped

Heavy imports (torch, samgeo) happen only inside :class:`LangSamSegmenter`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .aoi import CRS
from .vectorize import masks_to_gdf, nms

log = logging.getLogger(__name__)

TILE = 1024
OVERLAP = 256
PROMPTS = {"roof": "roof", "driveway": "driveway", "pool": "swimming pool", "tree": "tree"}
BOX_THRESHOLD = {"roof": 0.24, "driveway": 0.24, "pool": 0.30, "tree": 0.24}
TEXT_THRESHOLD = 0.24
MIN_AREA_SQFT = {"roof": 40.0, "driveway": 40.0, "pool": 40.0, "tree": 40.0}
# GroundingDINO occasionally returns a box covering most of the tile ("all roofs");
# such boxes give a meaningless SAM mask, so they are skipped.
MAX_BOX_FRACTION = 0.35


@dataclass(frozen=True)
class Window:
    row: int
    col: int
    height: int
    width: int

    @property
    def key(self) -> str:
        return f"r{self.row:05d}_c{self.col:05d}"


def tile_windows(width: int, height: int, size: int = TILE, overlap: int = OVERLAP) -> list[Window]:
    """Full-size windows covering the raster with at least ``overlap`` px between
    neighbours; starts are spread evenly so the last window does not hang off the edge."""
    stride = size - overlap

    def starts(n):
        if n <= size:
            return [0]
        k = int(np.ceil((n - size) / stride)) + 1
        return sorted({int(round(v)) for v in np.linspace(0, n - size, k)})

    return [Window(r, c, min(size, height), min(size, width))
            for r in starts(height) for c in starts(width)]


def inner_edges(win: Window, width: int, height: int) -> dict:
    """Which window edges are interior to the raster (i.e. shared with a neighbour)."""
    return {
        "top": win.row > 0, "left": win.col > 0,
        "bottom": win.row + win.height < height, "right": win.col + win.width < width,
    }


def touches_inner_edge(mask: np.ndarray, edges: dict, margin: int = 1) -> bool:
    m = np.asarray(mask, bool)
    return bool(
        (edges["top"] and m[:margin].any()) or (edges["bottom"] and m[-margin:].any())
        or (edges["left"] and m[:, :margin].any()) or (edges["right"] and m[:, -margin:].any())
    )


def window_transform(win: Window, transform):
    from rasterio.windows import Window as RWindow
    from rasterio.windows import transform as wtransform

    return wtransform(RWindow(win.col, win.row, win.width, win.height), transform)


def footprint_boxes(footprints, tile_transform, width: int, height: int, pad_ft: float = 4.0):
    """Pixel-space xyxy boxes for footprints whose padded bbox lies fully inside the tile."""
    if footprints is None or len(footprints) == 0:
        return np.zeros((0, 4)), []
    inv = ~tile_transform
    boxes, ids = [], []
    b = footprints.geometry.bounds
    for idx, (x0, y0, x1, y1) in zip(footprints.index, b.to_numpy(), strict=True):
        c0, r0 = inv @ (x0 - pad_ft, y1 + pad_ft)
        c1, r1 = inv @ (x1 + pad_ft, y0 - pad_ft)
        if c0 >= 0 and r0 >= 0 and c1 <= width and r1 <= height:
            boxes.append([c0, r0, c1, r1])
            ids.append(idx)
    return np.asarray(boxes, float).reshape(-1, 4), ids


class TileSegmenter:
    """Interface: return a list of (label, mask[H,W] bool, score, source) per tile."""

    name = "abstract"

    def segment(self, rgb: np.ndarray, boxes: np.ndarray, prompts: dict) -> list[tuple]:
        raise NotImplementedError


def detect_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LangSamSegmenter(TileSegmenter):
    """segment-geospatial LangSAM: GroundingDINO (text -> boxes) + SAM (boxes -> masks)."""

    name = "samgeo.LangSAM"

    def __init__(self, model_type: str = "vit_h", device: str | None = None):
        import torch
        from samgeo.text_sam import LangSAM

        self.torch = torch
        self.model = LangSAM(model_type=model_type)
        self.device = device or detect_device()
        self.model_type = model_type
        if self.model._sam_version != 1:
            raise ValueError("use a SAM 1 model_type (vit_h / vit_l / vit_b)")
        self.predictor = self.model.sam  # segment_anything.SamPredictor

    def _sam(self, rgb, boxes_xyxy):
        torch = self.torch
        if len(boxes_xyxy) == 0:
            return np.zeros((0, *rgb.shape[:2]), bool), np.zeros(0)
        b = torch.as_tensor(np.asarray(boxes_xyxy, dtype=np.float32))
        tb = self.predictor.transform.apply_boxes_torch(b, rgb.shape[:2]).to(self.predictor.device)
        masks, iou, _ = self.predictor.predict_torch(point_coords=None, point_labels=None,
                                                     boxes=tb, multimask_output=False)
        return masks[:, 0].cpu().numpy(), iou[:, 0].float().cpu().numpy()

    def segment(self, rgb, boxes, prompts):
        from PIL import Image

        pil = Image.fromarray(rgb)
        h, w = rgb.shape[:2]
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
            out = []
            for label, text in prompts.items():
                bx, logits, _ = self.model.predict_dino(pil, text, BOX_THRESHOLD.get(label, 0.25),
                                                       TEXT_THRESHOLD)
                bx = bx.numpy() if hasattr(bx, "numpy") else np.asarray(bx)
                logits = logits.numpy() if hasattr(logits, "numpy") else np.asarray(logits)
                if len(bx):
                    frac = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) / (h * w)
                    keep = frac <= MAX_BOX_FRACTION
                    bx, logits = bx[keep], logits[keep]
                masks, iou = self._sam(rgb, bx)
                for m, lg, q in zip(masks, logits, iou, strict=True):
                    out.append((label, m, float(lg) * float(q), "text"))
            if len(boxes):
                masks, iou = self._sam(rgb, boxes)
                for m, q in zip(masks, iou, strict=True):
                    out.append(("roof", m, float(q), "footprint_box"))
        return out


def segment_tile(segmenter: TileSegmenter, rgb, win: Window, transform, full_w, full_h,
                 footprints=None, prompts=PROMPTS, simplify_ft: float = 0.5):
    """Run one tile and return polygons (EPSG:2284) with inner-edge masks removed."""
    import geopandas as gpd
    import pandas as pd

    tt = window_transform(win, transform)
    boxes, _ = footprint_boxes(footprints, tt, win.width, win.height)
    edges = inner_edges(win, full_w, full_h)
    parts = []
    n_drop = 0
    for label, mask, score, source in segmenter.segment(rgb, boxes, prompts):
        if touches_inner_edge(mask, edges):
            n_drop += 1
            continue
        parts.append(masks_to_gdf([mask], [score], tt, label, simplify_ft,
                                  MIN_AREA_SQFT.get(label, 20.0),
                                  extra={"source": source, "tile": win.key}))
    log.info("tile %s: %d masks kept, %d dropped at inner edges", win.key, len(parts), n_drop)
    if not parts:
        return gpd.GeoDataFrame(columns=["label", "score", "instance", "source", "tile"],
                                geometry=[], crs=CRS)
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=CRS)


def segment_raster(image_path, segmenter: TileSegmenter, out_dir, footprints=None,
                   prompts=PROMPTS, windows: list[Window] | None = None,
                   tile: int = TILE, overlap: int = OVERLAP):
    """Segment every window of ``image_path``; checkpoints each tile to ``out_dir/tiles``.
    Returns the NMS-merged GeoDataFrame (also written to ``out_dir/sam_polygons.parquet``)."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window as RWindow

    out_dir = Path(out_dir)
    (out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    with rasterio.open(image_path) as src:
        W, H, transform = src.width, src.height, src.transform
        windows = windows if windows is not None else tile_windows(W, H, tile, overlap)
        for i, win in enumerate(windows):
            ck = out_dir / "tiles" / f"{win.key}.parquet"
            if ck.exists():
                continue
            rgb = src.read([1, 2, 3], window=RWindow(win.col, win.row, win.width, win.height))
            rgb = np.ascontiguousarray(np.moveaxis(rgb, 0, -1)).astype(np.uint8)
            if rgb.max() == 0:
                gpd.GeoDataFrame(columns=["label"], geometry=[], crs=CRS).to_parquet(ck)
                continue
            g = segment_tile(segmenter, rgb, win, transform, W, H, footprints, prompts)
            g.to_parquet(ck)
            log.info("tile %d/%d done", i + 1, len(windows))
    return merge_tiles(out_dir, [w.key for w in windows])


def merge_tiles(out_dir, keys=None):
    import geopandas as gpd
    import pandas as pd

    out_dir = Path(out_dir)
    files = sorted((out_dir / "tiles").glob("*.parquet"))
    if keys is not None:
        keys = set(keys)
        files = [f for f in files if f.stem in keys]
    parts = [gpd.read_parquet(f) for f in files]
    parts = [p for p in parts if len(p)]
    if not parts:
        merged = gpd.GeoDataFrame(columns=["label", "score"], geometry=[], crs=CRS)
    else:
        merged = nms(gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=CRS))
    merged.to_parquet(out_dir / "sam_polygons.parquet")
    return merged
