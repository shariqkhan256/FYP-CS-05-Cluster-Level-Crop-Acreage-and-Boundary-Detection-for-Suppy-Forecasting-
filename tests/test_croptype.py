import numpy as np

from cropacre.crop import croptype as ct
from cropacre.data.composites import VARIABLES, field_stats, month_windows, scene_indices
from cropacre.pipeline import _fill_months


def test_season_windows_match_survey():
    assert ct.season_window("rabi", 2026) == ("2025-10-01", "2026-04-30")
    assert ct.season_window("kharif", 2026) == ("2026-05-01", "2026-11-30")
    assert [m[2] for m in month_windows("2025-10-01", "2026-04-30")] == [
        "2025_10", "2025_11", "2025_12", "2026_01", "2026_02", "2026_03", "2026_04"]
    assert ct.season_name("rabi", 2026) == "Rabi 2025-26"


def test_indices_use_dn_scale_like_training():
    b = {k: np.array([v], np.float32) for k, v in dict(B2=500, B4=600, B8=3000, B11=1500).items()}
    ix = scene_indices(b)
    assert np.isclose(ix["NDVI"][0], (3000 - 600) / 3600)
    # DN-scale EVI: the "+1" is negligible, exactly as in the survey's GEE code
    assert np.isclose(ix["EVI"][0], 2.5 * 2400 / (3000 + 3600 - 3750 + 1))
    assert np.isclose(ix["SAVI"][0], 1.5 * 2400 / (3600 + 0.5))


def test_field_stats_mean_and_sd():
    labels = np.array([[1, 1, 2], [1, 0, 2]])
    data = np.zeros((1, len(VARIABLES), 2, 3), np.float32)
    data[0, 0] = [[1, 3, 10], [5, 99, np.nan]]
    X, cnt = field_stats(labels, data, np.array([1, 2]))
    assert cnt[:, 0].tolist() == [3, 1]          # field 2 has one NaN pixel
    assert np.isclose(X[0, 0, 0], 3.0)           # mean of 1, 3, 5
    assert np.isclose(X[0, 0, len(VARIABLES)], 2.0)  # sample sd of 1, 3, 5
    assert np.isclose(X[1, 0, 0], 10.0)


def test_fill_months_interpolates_gaps():
    X = np.zeros((1, 4, 2), np.float32)
    X[0, :, 0] = [1, 0, 3, 4]
    counts = np.array([[5, 0, 5, 5]])
    F, n = _fill_months(X, counts)
    assert n.tolist() == [3]
    assert np.isclose(F[0, 1, 0], 2.0)


def test_region_robust_threshold_is_more_conservative():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 100)
    hard = groups >= 8                                # two "unfamiliar" districts
    p_true = np.where(hard, rng.uniform(0.2, 0.6, 1000), rng.uniform(0.7, 1.0, 1000))
    P = np.stack([p_true, 1 - p_true], 1)
    y = np.zeros(1000, int)
    marginal, robust = ct.conformal_threshold(P, y, groups)
    assert robust >= marginal
    cov = ct.coverage_report(P, y, groups, robust)
    assert cov["coverage"] >= 0.9


def test_tempcnn_ensemble_learns_and_pickles():
    import pickle

    import pytest

    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    n, T, C = 400, 7, 28
    y = np.where(rng.random(n) < 0.5, "Wheat", "Mustard")
    X = rng.uniform(500, 3000, (n, T, C)).astype(np.float32)
    X[y == "Mustard", 3:5, 0] += 2500                     # a mid-season signal in one channel
    cnn = ct.TempCNNEnsemble(["Mustard", "Wheat"], seeds=(0,), epochs=8, batch=64).fit(X, y, log=lambda *_: None)
    cnn = pickle.loads(pickle.dumps(cnn))                 # weights are numpy: cacheable with joblib
    P = cnn.predict_proba(X)
    assert P.shape == (n, 2) and np.allclose(P.sum(1), 1, atol=1e-5)
    assert (np.array(["Mustard", "Wheat"])[P.argmax(1)] == y).mean() > 0.9


def test_tempcnn_device_choice(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    monkeypatch.setenv("CROPACRE_DEVICE", "cpu")
    assert ct.tempcnn_device(torch) == "cpu"
    monkeypatch.setenv("CROPACRE_DEVICE", "auto")
    monkeypatch.setattr(ct, "_DEVICE", None)
    assert ct.tempcnn_device(torch) == ("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        monkeypatch.setenv("CROPACRE_DEVICE", "cuda")
        with pytest.raises(RuntimeError):
            ct.tempcnn_device(torch)
