"""Full-AOI box-prompt SAM on CPU (no Hugging Face downloads needed).

Prompts: HRGeo footprints + LiDAR seed pieces (outputs/lidar_seed_prompts.geojson), each
mask clipped to its box.  vit_b, ~20 s per 1024 px tile on 4 CPU cores (~30 min for the
90 Larchmont tiles).  Output: data/sam_cpu_vitb_boxes/sam_polygons.parquet, used by
notebook 04 when no Colab (LangSAM) output exists.

    python scripts/run_sam_cpu_boxes.py [--model vit_b] [--out data/sam_cpu_vitb_boxes]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import geopandas as gpd

from hrroofs.segment import SamBoxSegmenter, box_prompts, detect_device, segment_raster

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="vit_b")
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--image", default="data/raw/vgin_VBMP2025_WGS_1ft.tif")
ap.add_argument("--out", default="data/sam_cpu_vitb_boxes")
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
t = time.time()
seg = SamBoxSegmenter(a.model, checkpoint=a.checkpoint)
fp = gpd.read_file("data/raw/footprints.geojson")
seeds_path = Path("outputs/lidar_seed_prompts.geojson")
seeds = gpd.read_file(seeds_path) if seeds_path.exists() else None
prompts = box_prompts(fp, seeds)
out = segment_raster(a.image, seg, a.out, footprints=prompts)
run = {"backend": seg.name, "model_type": a.model, "device": detect_device(),
       "prompts": prompts.prompt.value_counts().to_dict(), "seconds": round(time.time() - t, 1),
       "n_polygons": len(out), "by_source": out.source.value_counts().to_dict()}
Path(a.out, "run.json").write_text(json.dumps(run, indent=2))
print(json.dumps(run, indent=2))
