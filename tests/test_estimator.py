"""Verify the stratified estimator against the published worked example of
Olofsson et al. (2014), RSE 148:42-57, section 5 (Tables 8-10)."""

import numpy as np
import pytest

from cropacre.acreage.estimator import stratified_area_estimate
from cropacre.acreage.sampling import allocate, cochran_sample_size

CLASSES = ["deforestation", "gain", "stable_forest", "stable_nonforest"]
# mapped area in pixels (30 m Landsat)
AREAS = {"deforestation": 200_000, "gain": 150_000, "stable_forest": 3_200_000, "stable_nonforest": 6_450_000}
# sample error matrix, rows = map, cols = reference (Olofsson et al. 2014, Table 8)
COUNTS = np.array([[66, 0, 5, 4],
                   [0, 55, 8, 12],
                   [1, 0, 153, 11],
                   [2, 1, 9, 313]])


def _samples():
    m, r = [], []
    for i, ci in enumerate(CLASSES):
        for j, cj in enumerate(CLASSES):
            m += [ci] * COUNTS[i, j]
            r += [cj] * COUNTS[i, j]
    return np.array(m), np.array(r)


def test_olofsson_2014_worked_example():
    m, r = _samples()
    est = stratified_area_estimate(m, r, AREAS, CLASSES)
    # published: deforestation 235,086 px +- 68,418 px (95 % CI) -> 21,158 ha +- 6,158 ha
    assert est.adjusted_area_m2["deforestation"] == pytest.approx(235_086, abs=2)
    half = est.ci95_high_m2["deforestation"] - est.adjusted_area_m2["deforestation"]
    assert half == pytest.approx(68_418, rel=0.005)
    # published accuracies: U = .88 .73 .93 .96 ; P = .75 .85 .93 .96 ; O = .95
    assert est.users_accuracy.round(2).tolist() == [0.88, 0.73, 0.93, 0.96]
    assert est.producers_accuracy.round(2).tolist() == [0.75, 0.85, 0.93, 0.96]
    assert round(est.overall_accuracy, 2) == 0.95
    # area proportions must sum to 1 and adjusted areas to the total area
    assert est.adjusted_area_m2.sum() == pytest.approx(sum(AREAS.values()))


def test_perfect_map_has_zero_uncertainty():
    m = np.array(["a"] * 10 + ["b"] * 10)
    est = stratified_area_estimate(m, m.copy(), {"a": 300.0, "b": 700.0})
    assert est.adjusted_area_m2["a"] == pytest.approx(300.0)
    assert est.se_area_m2["a"] == pytest.approx(0.0)


def test_requires_two_samples_per_stratum():
    with pytest.raises(ValueError):
        stratified_area_estimate(np.array(["a", "b", "b"]), np.array(["a", "b", "b"]), {"a": 1.0, "b": 1.0})


def test_sample_size_and_allocation():
    w = {"a": 0.2, "b": 0.8}
    n = cochran_sample_size(w, {"a": 0.7, "b": 0.95}, target_se_overall=0.01)
    assert n > 100
    al = allocate(n, w, min_per_stratum=50)
    assert sum(al.values()) >= n and min(al.values()) >= 50


def test_offset_rule_detects_already_corrected_dns():
    from cropacre.data.sentinel2 import _offset_applied_empirically

    rng = np.random.default_rng(0)
    clear = np.ones((100, 100), bool)
    corrected = rng.integers(150, 3000, (100, 100))      # dark pixels ~150 DN -> offset already removed
    with_offset = corrected + 1000                         # baseline >= 04.00 raw DNs carry +1000
    # metadata says "not applied" but pixels prove it was -> override to True
    assert _offset_applied_empirically(corrected, clear, False) is True
    # genuinely uncorrected data -> metadata kept
    assert _offset_applied_empirically(with_offset, clear, False) is False
    # bright corrected scene (bare soil, no dark pixels) -> metadata "applied" is trusted
    bright = rng.integers(1100, 4000, (100, 100))
    assert _offset_applied_empirically(bright, clear, True) is True
