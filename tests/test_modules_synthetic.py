"""Module 1 + 2 code-path tests on a synthetic scene with known truth."""

import geopandas as gpd
import numpy as np
import pytest

from cropacre import units
from cropacre.boundary.area import add_area_columns, geodesic_area_m2
from cropacre.boundary.evaluate import evaluate_boundaries
from cropacre.boundary.segment import delineate, polygonize
from cropacre.config import BoundaryConfig
from cropacre.crop import classify, cluster
from cropacre.crop.features import build_field_features
from cropacre.data.sentinel2 import reflectance
from cropacre.indices import compute_indices
from tests.synthetic import make_scene


@pytest.fixture(scope="module")
def scene():
    return make_scene()


@pytest.fixture(scope="module")
def seg(scene):
    refl = reflectance(scene["cube"])
    ndvi = compute_indices(refl, ["NDVI"])["NDVI"]
    cfg = BoundaryConfig(use_ftw=False, min_field_m2=2000)
    return refl, delineate(refl, ndvi, scene["dates"], scene["grid"], cfg, log=lambda *_: None)


def _truth_polys(scene, crop_only=True):
    t = scene["truth"].copy()
    if crop_only:
        for f, c in scene["crop_of"].items():
            if c == "fallow":
                t[t == f] = 0
    return polygonize(t, scene["grid"].transform, scene["grid"].crs)


def test_units():
    assert units.m2_to_acres(4046.8564224) == pytest.approx(1.0)
    assert units.m2_to_kanal(4046.8564224) == pytest.approx(8.0)
    assert units.m2_to_marla(4046.8564224) == pytest.approx(160.0)


def test_geodesic_area_of_known_square():
    # 1 km x 1 km square in UTM 42N -> geodesic area within the UTM scale-factor error (< 0.1 %)
    from shapely.geometry import box

    sq = gpd.GeoSeries([box(730000, 3620000, 731000, 3621000)], crs=32642).to_crs(4326).iloc[0]
    assert geodesic_area_m2(sq) == pytest.approx(1e6, rel=1e-3)


def test_boundaries_recover_synthetic_fields(seg, scene):
    _, res = seg
    ref = _truth_polys(scene)
    m = evaluate_boundaries(res.fields, ref)
    assert m["pixel_iou"] > 0.85, m
    assert m["object_miou"] > 0.6, m
    assert m["detection_rate"] > 0.6, m


def test_area_columns_consistent(seg):
    _, res = seg
    f = add_area_columns(res.fields)
    # UTM vs geodesic difference must equal the predicted k^2 distortion to within 0.05 %
    assert np.allclose(f.utm_vs_geodesic_pct, f.utm_k2_expected_pct, atol=0.05)
    # raster pixel area vs polygon area: small for fields of >= 2000 m2
    assert f.raster_vs_geodesic_pct.abs().median() < 2.0


def test_features_clusters_and_chlorophyll_ablation(seg, scene):
    refl, res = seg
    # use TRUE field labels for features so the classifier test isolates Module 2
    up = 2
    truth_work = np.kron(scene["truth"], np.ones((up, up), np.int32))
    ids = np.unique(scene["truth"])
    ids = ids[ids > 0]
    F, series, groups, _ = build_field_features(refl, scene["dates"], "2025-01-01", "2025-12-31", truth_work, up,
                                                ids, step_days=10, log=lambda *_: None)
    assert len(F) == len(ids) and not series.empty
    assert set(groups) >= {"broadband", "chlorophyll", "phenology", "ndvi_only"}
    cl, _, k = cluster.cluster_fields(F)
    assert k >= 2

    y = np.array([scene["crop_of"][i] for i in ids])
    keep = y != "fallow"
    Fk, yk = F[keep], y[keep]
    cen_x = (ids[keep] % 20) * 1000.0  # pseudo spatial blocks
    grp = classify.spatial_blocks(cen_x, np.zeros_like(cen_x), 1000)
    abl = classify.feature_ablation(Fk, yk, grp, groups, kinds=("rf",)).set_index("feature_set")
    # crop_a and crop_b share NDVI and differ only in red-edge chlorophyll by construction
    assert abl.loc["Broadband + chlorophyll (red-edge)", "overall_accuracy"] > \
        abl.loc["NDVI only", "overall_accuracy"] + 0.15
