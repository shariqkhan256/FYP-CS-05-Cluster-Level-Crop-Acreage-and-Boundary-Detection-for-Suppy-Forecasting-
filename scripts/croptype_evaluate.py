"""Evaluate the crop-type model: benchmark against published models + chlorophyll ablation.

1. Benchmark: the paper's own held-out-district test split (results/<season>/meta_test.csv in
   github.com/rms-ali247/conformal-crop-sits). Our LightGBM is trained on every other surveyed
   field and scored on exactly the same test fields as the eight models of Ali et al. (2026).
2. Ablation ("does chlorophyll help?"): the same test, plus leave-<district>-out, repeated for
   three feature sets - broadband bands only, + red-edge bands, + chlorophyll indices.
3. Ensemble: the production model (LightGBM + TempCNN, chlorophyll features) on both tests,
   against LightGBM alone (needs PyTorch).

    python scripts/croptype_evaluate.py [--district Mianwali] [--cache data_cache]

Writes <cache>/models/benchmark_<season>.csv, ablation_<season>.csv and ensemble_<season>.csv; the pipeline's
croptype stage attaches both to croptype.json and the dashboard plots them.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cropacre.crop import croptype as ct  # noqa: E402
from cropacre.data.sentinel2 import keep_awake  # noqa: E402

REPO = "https://raw.githubusercontent.com/rms-ali247/conformal-crop-sits/HEAD"
# Published test scores (experiments/<model>/results/<season>/test_report.txt of the repo above,
# same test split, spatial CV, cross-entropy loss): (overall accuracy, macro-F1)
PAPER = {
    "rabi": {"MS-S4 (PhenoSSM)": (0.9280, 0.8268), "S4D": (0.9124, 0.8047), "Random Forest": (0.9162, 0.7996),
             "L-TAE": (0.9080, 0.7942), "Transformer": (0.9077, 0.7932), "MSTACNN": (0.9047, 0.7845),
             "TempCNN": (0.8971, 0.7838), "LSTM": (0.9012, 0.7773)},
    "kharif": {"MS-S4 (PhenoSSM)": (0.9314, 0.7307), "Transformer": (0.9314, 0.7315), "MSTACNN": (0.9270, 0.7231),
               "L-TAE": (0.9238, 0.7051), "S4D": (0.9272, 0.7043), "LSTM": (0.9212, 0.6997),
               "TempCNN": (0.9174, 0.6814), "Random Forest": (0.9161, 0.6649)},
}


def test_ids(cache: Path, season: str) -> pd.DataFrame:
    p = ct.reference_dir(cache) / "paper_split" / f"meta_test_{season}.csv"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"{REPO}/results/{season}/meta_test.csv",
                                     headers={"User-Agent": "cropacre-fyp-prototype/0.1"})
        p.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    return pd.read_csv(p)


def run(cache: Path, season: str, district: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, y, meta = ct.load_reference(cache, season)
    classes = sorted(set(y))
    test = meta.ID.isin(set(test_ids(cache, season).ID)).values
    local = (meta.District == district).values
    bench, abl, ens = [], [], []
    for fs in ct.FEATURE_SETS:
        F = ct.engineer(X, fs)
        m = ct.make_lgbm(0).fit(F[~test], y[~test], sample_weight=ct._class_weights(y[~test]))
        r = ct.metrics(y[test], m.predict(F[test]), classes)
        if fs == "chlorophyll" and ct._torch() is not None:
            for name, te in (("held-out districts", test), (district, local)):
                if te.sum() < 30:
                    continue
                lg = m if te is test else ct.make_lgbm(0).fit(F[~te], y[~te], sample_weight=ct._class_weights(y[~te]))
                cnn = ct.TempCNNEnsemble(classes).fit(X[~te], y[~te])
                for model, P in (("LightGBM", ct.combined_proba(lg, None, F[te], X[te], classes)),
                                 ("LightGBM + TempCNN", ct.combined_proba(lg, cnn, F[te], X[te], classes))):
                    pred = np.array(classes)[P.argmax(1)]
                    re = ct.metrics(y[te], pred, classes)
                    ens.append(dict(season=season, test=name, model=model, overall_accuracy=re["overall_accuracy"],
                                    macro_f1=re["macro_f1"], share_error=share_error(y[te], pred, classes)))
                    print(f"{season} ensemble check, {name}: {ens[-1]}", flush=True)
                    if te is test and model == "LightGBM + TempCNN":
                        bench.append(dict(season=season, model="LightGBM + TempCNN ensemble (this project)",
                                          overall_accuracy=re["overall_accuracy"], macro_f1=re["macro_f1"],
                                          source="this project"))
        row = dict(season=season, feature_set=fs, n_features=F.shape[1], cv_oa=r["overall_accuracy"],
                   cv_macro_f1=r["macro_f1"])
        if local.sum() >= 30:
            ml = ct.make_lgbm(0).fit(F[~local], y[~local], sample_weight=ct._class_weights(y[~local]))
            rl = ct.metrics(y[local], ml.predict(F[local]), classes)
            row.update(local_oa=rl["overall_accuracy"], local_macro_f1=rl["macro_f1"])
        abl.append(row)
        print(f"{season} {fs}: {row}", flush=True)
        if fs in ("chlorophyll", "broadband"):
            name = {"chlorophyll": "LightGBM + chlorophyll features (this project)",
                    "broadband": "LightGBM, broadband only (this project)"}[fs]
            bench.append(dict(season=season, model=name, overall_accuracy=r["overall_accuracy"],
                              macro_f1=r["macro_f1"], source="this project"))
    for k, (oa, f1) in PAPER[season].items():
        bench.append(dict(season=season, model=k, overall_accuracy=oa, macro_f1=f1, source="Ali et al. 2026"))
    return pd.DataFrame(bench).sort_values("macro_f1", ascending=False), pd.DataFrame(abl), pd.DataFrame(ens)


def share_error(y_true, y_pred, classes) -> float:
    """Total-variation distance between true and mapped crop shares (what acreage depends on)."""
    t = pd.Series(y_true).value_counts(normalize=True)
    p = pd.Series(y_pred).value_counts(normalize=True)
    return float(sum(abs(t.get(c, 0) - p.get(c, 0)) for c in classes) / 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--district", default="Mianwali")
    ap.add_argument("--seasons", nargs="+", default=["rabi", "kharif"])
    a = ap.parse_args()
    with keep_awake():
        for s in a.seasons:
            bench, abl, ens = run(Path(a.cache), s, a.district)
            out = Path(a.cache) / "models"
            out.mkdir(parents=True, exist_ok=True)
            bench.to_csv(out / f"benchmark_{s}.csv", index=False)
            abl.to_csv(out / f"ablation_{s}.csv", index=False)
            if len(ens):
                ens.to_csv(out / f"ensemble_{s}.csv", index=False)
            print(bench.round(4).to_string(index=False), "\n", abl.round(4).to_string(index=False), "\n",
                  ens.round(4).to_string(index=False), flush=True)
