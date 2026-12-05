import numpy as np

from hrroofs.lidar import GridAccumulator, despike, fill_nan, gps_to_date, upsample


def synthetic_scene(grid, rng, ground_z=10.0):
    """Flat ground at 10 ft, a 20 ft-tall flat roof (class 6), a tree (multi-return)."""
    xmin, ymin, xmax, ymax = grid.bounds
    n = 40000
    x = rng.uniform(xmin, xmax, n)
    y = rng.uniform(ymin, ymax, n)
    z = np.full(n, ground_z) + rng.normal(0, 0.05, n)
    cls = np.full(n, 2)
    ret = np.ones(n, int)
    nret = np.ones(n, int)
    roof = (x > xmin + 15) & (x < xmin + 45) & (y > ymin + 15) & (y < ymin + 45)
    z[roof] = ground_z + 20
    cls[roof] = 6
    tree = (x > xmin + 60) & (x < xmin + 80) & (y > ymin + 60) & (y < ymin + 80)
    # tree: first returns in the crown, last returns on the ground
    first = tree & (rng.random(n) < 0.5)
    last = tree & ~first
    z[first] = ground_z + 35
    cls[first] = 5
    ret[tree] = np.where(first[tree], 1, 2)
    nret[tree] = 2
    cls[last] = 2
    return x, y, z, cls, ret, nret, roof, tree


def test_ndsm_drops_noise_and_spike(grid3, rng):
    x, y, z, cls, ret, nret, roof, tree = synthetic_scene(grid3, rng)
    xmin, ymin, *_ = grid3.bounds
    # classified noise: high-noise point 300 ft up (class 18) and low noise (class 7)
    nx = np.array([xmin + 5, xmin + 7])
    ny = np.array([ymin + 5, ymin + 7])
    nz = np.array([310.0, -50.0])
    # an unclassified 80 ft spike in one 3 ft cell of open ground
    sx, sy = np.array([xmin + 85.5]), np.array([ymin + 10.5])
    acc = GridAccumulator(grid3)
    acc.add(np.r_[x, nx, sx], np.r_[y, ny, sy], np.r_[z, nz, 90.0], np.r_[cls, 18, 7, 1],
            np.r_[ret, 1, 1, 1], np.r_[nret, 1, 1, 1])
    p = acc.finalize(despike_ft=30)
    assert p["stats"]["noise_dropped"] == 2
    assert p["stats"]["spikes_removed"] == 1
    assert np.nanmax(p["ndsm"]) < 40  # neither the 300 ft noise nor the 80 ft spike
    r, c = grid3.cell_index(np.array([xmin + 85.5]), np.array([ymin + 10.5]))
    assert p["ndsm"][r[0], c[0]] < 1.0
    # roof ~20 ft, tree ~35 ft, open ground ~0
    rr, rc = grid3.cell_index(np.array([xmin + 30]), np.array([ymin + 30]))
    assert abs(p["ndsm"][rr[0], rc[0]] - 20) < 0.5
    tr, tc = grid3.cell_index(np.array([xmin + 70]), np.array([ymin + 70]))
    assert abs(p["ndsm"][tr[0], tc[0]] - 35) < 0.5
    assert np.all(p["ndsm"] >= 0)


def test_multi_return_share(grid3, rng):
    x, y, z, cls, ret, nret, roof, tree = synthetic_scene(grid3, rng)
    acc = GridAccumulator(grid3)
    acc.add(x, y, z, cls, ret, nret)
    p = acc.finalize()
    xmin, ymin, *_ = grid3.bounds
    tr, tc = grid3.cell_index(np.array([xmin + 70]), np.array([ymin + 70]))
    rr, rc = grid3.cell_index(np.array([xmin + 30]), np.array([ymin + 30]))
    # tree cells: half the points are first-of-two -> share ~0.5; roof: 0
    assert 0.3 < p["multi_return"][tr[0], tc[0]] < 0.7
    assert p["multi_return"][rr[0], rc[0]] == 0.0
    assert p["bldg_share"][rr[0], rc[0]] == 1.0


def test_fill_only_nan_cells():
    a = np.arange(25, dtype=float).reshape(5, 5)
    a[2, 2] = np.nan
    a[0, 4] = np.nan
    f = fill_nan(a)
    valid = ~np.isnan(a)
    assert np.array_equal(f[valid], a[valid])  # untouched
    assert np.isfinite(f).all()
    assert 6 < f[2, 2] < 18


def test_dtm_holes_filled_under_roof(grid3, rng):
    x, y, z, cls, ret, nret, roof, tree = synthetic_scene(grid3, rng)
    acc = GridAccumulator(grid3)
    acc.add(x, y, z, cls, ret, nret)
    p = acc.finalize()
    # no ground under the roof -> those DTM cells were NaN and got filled near 10 ft
    assert p["stats"]["dtm_nan_filled_cells"] > 0
    assert np.nanmax(np.abs(p["dtm"] - 10)) < 0.5


def test_despike_keeps_roof_edges():
    a = np.zeros((7, 7))
    a[2:5, 2:5] = 25.0  # a 3x3-cell roof: each cell has a neighbour at the same height
    out, n = despike(a, 20)
    assert n == 0 and np.array_equal(out, a)


def test_upsample_nested():
    a = np.array([[1, 2], [3, 4]])
    u = upsample(a, 3)
    assert u.shape == (6, 6) and u[0, 2] == 1 and u[5, 5] == 4


def test_gps_date():
    # 2024-02-15 00:00 UTC in adjusted standard GPS time
    import datetime as dt

    secs = (dt.datetime(2024, 2, 15, 12, tzinfo=dt.timezone.utc)
            - dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)).total_seconds() - 1e9
    assert gps_to_date(secs) == "2024-02-15"
