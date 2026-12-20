"""Module 2b - Supervised crop identification with VGreen ground-truth plots.

* Models: Random Forest (the most used, robust baseline in S2 crop-type mapping,
  incl. the Punjab studies) and LightGBM gradient boosting (used with
  AlphaEarth/Presto features in the Indian-Punjab rice study).
* Validation is *spatial*: fields are grouped into blocks (default 1 km) and
  whole blocks are held out (StratifiedGroupKFold). Random splits of adjacent
  fields inflate accuracy through spatial autocorrelation - the proposal's
  validation design explicitly requires spatially separated test fields.
* Feature-set ablation answers the research question "do red-edge chlorophyll
  indices (and AlphaEarth embeddings) improve on NDVI alone for VGreen's crop?"
  with the project's own data instead of assuming it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold


def spatial_blocks(centroids_x: np.ndarray, centroids_y: np.ndarray, block_m: float) -> np.ndarray:
    bx = np.floor(centroids_x / block_m).astype(np.int64)
    by = np.floor(centroids_y / block_m).astype(np.int64)
    return bx * 100_000 + by


def make_model(kind: str, seed: int = 0):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=1, class_weight="balanced",
                                      n_jobs=-1, random_state=seed)
    if kind == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.5, class_weight="balanced",
                              random_state=seed, verbose=-1)
    raise ValueError(kind)


def _prep(X: pd.DataFrame) -> pd.DataFrame:
    # RF in sklearn handles NaN since 1.4; LightGBM natively. Keep NaN, drop all-NaN columns.
    return X.loc[:, X.notna().any()]


def cross_validate(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, kind: str = "rf",
                   n_splits: int = 5, seed: int = 0) -> dict:
    X = _prep(X)
    n_groups = len(np.unique(groups))
    k = int(min(n_splits, n_groups, np.min(np.unique(y, return_counts=True)[1])))
    if k < 2:
        raise ValueError("Need >= 2 spatial blocks and >= 2 samples per class for spatial CV.")
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.empty(len(y), dtype=object)
    for tr, te in cv.split(X, y, groups):
        m = make_model(kind, seed).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
    labels = np.unique(y)
    p, r, f, s = precision_recall_fscore_support(y, oof, labels=labels, average=None, zero_division=0)
    return dict(
        model=kind, folds=k, overall_accuracy=accuracy_score(y, oof),
        macro_f1=f1_score(y, oof, average="macro"), kappa=cohen_kappa_score(y, oof),
        per_class=pd.DataFrame(dict(cls=labels, precision=p, recall=r, f1=f, support=s)),
        confusion=pd.DataFrame(confusion_matrix(y, oof, labels=labels), index=labels, columns=labels),
        oof=oof,
    )


def feature_ablation(X: pd.DataFrame, y, groups, feature_groups: dict, kinds=("rf",), seed=0) -> pd.DataFrame:
    """Compare feature sets: NDVI only -> + red-edge chlorophyll -> + moisture/phenology -> + AEF."""
    sets = {
        "NDVI only": feature_groups["ndvi_only"],
        "Broadband (NDVI, EVI)": feature_groups["broadband"],
        "Broadband + chlorophyll (red-edge)": feature_groups["broadband"] + feature_groups["chlorophyll"],
        "All spectral + phenology": (feature_groups["broadband"] + feature_groups["chlorophyll"]
                                     + feature_groups["moisture"] + feature_groups["phenology"]),
    }
    if feature_groups.get("aef"):
        sets["AlphaEarth embeddings only"] = feature_groups["aef"]
        sets["All spectral + phenology + AlphaEarth"] = sets["All spectral + phenology"] + feature_groups["aef"]
    rows = []
    for name, cols in sets.items():
        cols = [c for c in dict.fromkeys(cols) if c in X]
        if not cols:
            continue
        for kind in kinds:
            r = cross_validate(X[cols], y, groups, kind, seed=seed)
            rows.append(dict(feature_set=name, model=kind, n_features=len(cols),
                             overall_accuracy=r["overall_accuracy"], macro_f1=r["macro_f1"], kappa=r["kappa"]))
    return pd.DataFrame(rows)


def grouped_importance(X: pd.DataFrame, y, feature_groups: dict, seed=0, n_repeats=5) -> pd.DataFrame:
    """Permutation importance summed per feature group (on a 30 % hold-out)."""
    from sklearn.model_selection import train_test_split

    X = _prep(X)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    m = make_model("rf", seed).fit(Xtr, ytr)
    pi = permutation_importance(m, Xte, yte, n_repeats=n_repeats, random_state=seed, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X.columns)
    rows = []
    for g, cols in feature_groups.items():
        if g == "ndvi_only":
            continue
        cols = [c for c in cols if c in imp]
        rows.append(dict(group=g, importance=float(imp[cols].sum()) if cols else 0.0, n_features=len(cols)))
    top = imp.sort_values(ascending=False).head(20)
    return pd.DataFrame(rows).sort_values("importance", ascending=False), top


def fit_predict(X_train: pd.DataFrame, y_train, X_all: pd.DataFrame, kind="rf", seed=0):
    cols = [c for c in _prep(X_train).columns]
    m = make_model(kind, seed).fit(X_train[cols], y_train)
    proba = m.predict_proba(X_all[cols])
    return m, pd.DataFrame(proba, index=X_all.index, columns=m.classes_)
