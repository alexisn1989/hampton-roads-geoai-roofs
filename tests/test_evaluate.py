import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hrroofs.aoi import CRS
from hrroofs.evaluate import (
    PENDING,
    STRATA,
    evaluate,
    load_ground_truth,
    match_polygons,
    overhang_error,
    pixel_confusion,
    prf,
    sample_strata,
    stratify_parcels,
    write_gt_template,
)
from hrroofs.report import BEGIN, END, metrics_markdown, update_readme


def test_iou_prf_math():
    gt = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)]
    pred = [box(0, 0, 10, 10),            # IoU 1
            box(22, 0, 32, 10),           # IoU 8/12 = 0.667
            box(45, 0, 55, 10),           # IoU 5/15 = 0.333 -> no match
            box(100, 100, 110, 110)]      # FP
    m = match_polygons(pred, gt)
    assert (m.tp, m.fp, m.fn) == (2, 2, 1)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(2 / 3)
    assert m.f1 == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert m.mean_iou == pytest.approx((1 + 8 / 12) / 2)
    assert m.mean_best_iou == pytest.approx((1 + 8 / 12 + 1 / 3) / 3)
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_one_to_one_matching():
    gt = [box(0, 0, 10, 10)]
    pred = [box(0, 0, 10, 10), box(0, 0, 10, 9.5)]
    m = match_polygons(pred, gt)
    assert (m.tp, m.fp, m.fn) == (1, 1, 0)


def test_pixel_confusion():
    region = [box(0, 0, 100, 100)]
    gt = [box(0, 0, 50, 100)]
    pred = [box(25, 0, 75, 100)]
    c = pixel_confusion(pred, gt, region)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2500, 2500, 2500, 2500)
    assert c["iou"] == pytest.approx(1 / 3)


def test_overhang_error():
    e = overhang_error([10, 20, np.nan], [15, 20, 5])
    assert e == {"n": 2, "mae_pct_pts": 2.5, "bias_pct_pts": -2.5}


def _parcels(n=120, seed=0):
    rng = np.random.default_rng(seed)
    geoms = [box(i * 100, 0, i * 100 + 90, 90) for i in range(n)]
    p = gpd.GeoDataFrame({"GPIN": [f"G{i:04d}" for i in range(n)]}, geometry=geoms, crs=CRS)
    m = pd.DataFrame({"mismatch": rng.random(n), "veg_frac": rng.random(n)}, index=p.index)
    return p, m


def test_stratified_template_and_pending(tmp_path):
    p, m = _parcels()
    s = stratify_parcels(m)
    sample = sample_strata(s, STRATA, seed=7)
    assert sample.value_counts().to_dict() == STRATA
    assert sample.equals(sample_strata(s, STRATA, seed=7))  # reproducible
    path = tmp_path / "gt.gpkg"
    written = write_gt_template(path, p, sample, s, seed=7)
    assert len(written) == 50 and set(written["seed"]) == {7}
    import pyogrio

    assert {n: t for n, t in pyogrio.list_layers(path)} == {
        "parcels": "Polygon", "roof": "Polygon", "impervious": "Polygon", "overhang": "Polygon"}
    assert load_ground_truth(path) is None
    assert evaluate(None, {}) == {"status": PENDING}
    md = metrics_markdown({"status": PENDING})
    assert "pending ground truth" in md and "%" not in md


def test_evaluate_with_labels(tmp_path):
    p, m = _parcels()
    s = stratify_parcels(m)
    sample = sample_strata(s, STRATA, seed=1)
    path = tmp_path / "gt.gpkg"
    written = write_gt_template(path, p, sample, s, seed=1)
    roofs = [g.buffer(-30) for g in written.geometry]
    gt_roof = gpd.GeoDataFrame({"gt_id": written["gt_id"]}, geometry=roofs, crs=CRS)
    gt_roof.to_file(path, layer="roof", driver="GPKG")
    gt = load_ground_truth(path)
    gt["parcels"] = written
    pred_good = gt_roof.copy()
    pred_shift = gt_roof.copy()
    pred_shift["geometry"] = pred_shift.translate(20, 0)  # IoU 10/50 -> misses
    res = evaluate(gt, {"sam": pred_good, "hrgeo_footprint": pred_shift})
    assert res["status"] == "ok" and res["n_parcels_labelled"] == 50
    assert res["methods"]["sam"]["overall"]["f1"] == pytest.approx(1.0)
    assert res["methods"]["hrgeo_footprint"]["overall"]["tp"] == 0
    assert res["methods"]["sam"]["weighted"]["f1"] == pytest.approx(1.0)
    assert set(res["methods"]["sam"]["per_stratum"]) == set(STRATA)
    md = metrics_markdown(res)
    assert "| SAM / LangSAM roofs | 1.000 | 1.000 | 1.000 |" in md


def test_readme_block_replaced(tmp_path):
    r = tmp_path / "README.md"
    r.write_text(f"a\n{BEGIN}\nold\n{END}\nb\n")
    assert update_readme(r, "new table")
    assert r.read_text() == f"a\n{BEGIN}\nnew table\n{END}\nb\n"
