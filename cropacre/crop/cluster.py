"""Module 2c - Unsupervised crop grouping (works before VGreen labels arrive).

Fields are clustered on their smoothed NDVI and red-edge chlorophyll (CIre)
time-profiles plus phenology metrics. Fields of the same crop sown in the same
window share a characteristic profile, so clusters approximate crop/cropping
pattern groups. An analyst (or a handful of VGreen-verified fields) then names
each cluster; `name_clusters` turns that into a field-level crop map.
This is a bootstrapping/exploration tool - final acreage must use the
supervised model + reference sample (Module 3), never cluster labels alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def cluster_fields(F: pd.DataFrame, k: int | None = None, k_range=range(2, 9), seed: int = 0):
    cols = [c for c in F if (c.startswith("NDVI_d") or c.startswith("CIre_d")
                             or c.endswith(("_peak_day", "_sos_day", "_eos_day", "_los_days", "_amp", "_max")))]
    ok = F[cols].notna().mean(axis=1) > 0.8
    X = SimpleImputer(strategy="median").fit_transform(F.loc[ok, cols])
    Xs = StandardScaler().fit_transform(X)
    Z = PCA(n_components=min(10, Xs.shape[1], Xs.shape[0] - 1), random_state=seed).fit_transform(Xs)
    scores = {}
    if k is None:
        for kk in k_range:
            if kk >= len(Z):
                break
            lab = KMeans(kk, n_init=10, random_state=seed).fit_predict(Z)
            scores[kk] = silhouette_score(Z, lab, sample_size=min(5000, len(Z)), random_state=seed)
        k = max(scores, key=scores.get)
    km = KMeans(k, n_init=20, random_state=seed).fit(Z)
    out = pd.Series(-1, index=F.index, name="cluster")
    out[ok] = km.labels_
    return out, scores, k


def cluster_profiles(series: pd.DataFrame, clusters: pd.Series, index: str = "NDVI") -> pd.DataFrame:
    s = series[series["index"] == index].merge(clusters.rename("cluster"), left_on="field_id", right_index=True)
    s = s[s.cluster >= 0]
    return s.groupby(["cluster", "date"])["value"].agg(["mean", "std", "count"]).reset_index()


def name_clusters(clusters: pd.Series, names: dict[int, str]) -> pd.Series:
    return clusters.map(lambda c: names.get(int(c), "unlabelled")).rename("crop_from_cluster")
