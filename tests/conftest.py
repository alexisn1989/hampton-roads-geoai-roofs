import numpy as np
import pytest

from hrroofs.aoi import Grid


@pytest.fixture
def grid3():
    # 30 x 30 cells of 3 ft = 90 x 90 ft, on the project lattice
    return Grid(12124000.0, 3491100.0, 30, 30, 3.0)


@pytest.fixture
def grid1(grid3):
    return grid3.refine(3)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
