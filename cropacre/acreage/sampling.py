"""Module 3b - Reference-sample design for VGreen field staff.

Olofsson et al. (2014) recommend a stratified random sample with the map
classes as strata. Points (not fields) are the sampling unit so that the
inclusion probability is proportional to area, which keeps the estimator in
estimator.py unbiased for area; each point carries the id of the field it falls
in, so staff visit that field and record the crop actually growing.

Sample size (Olofsson et al. 2014, eq. 13, Cochran 1977):
    n = ( sum_i W_i S_i / S(O) )^2,   S_i = sqrt(U_i (1 - U_i))
with conjectured user's accuracies U_i and a target standard error S(O) of
overall accuracy. Allocation: a minimum per stratum (rare target-crop strata
need enough points for a usable user's accuracy), the rest proportional to area.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point


def cochran_sample_size(weights: dict, expected_users_acc: dict, target_se_overall: float = 0.02) -> int:
    s = sum(weights[i] * np.sqrt(expected_users_acc[i] * (1 - expected_users_acc[i])) for i in weights)
    return int(np.ceil((s / target_se_overall) ** 2))


def allocate(n_total: int, weights: dict, min_per_stratum: int = 30) -> dict:
    k = len(weights)
    n_total = max(n_total, k * min_per_stratum)
    base = {i: min_per_stratum for i in weights}
    rest = n_total - k * min_per_stratum
    prop = {i: int(round(rest * w)) for i, w in weights.items()}
    return {i: base[i] + prop[i] for i in weights}


def sample_points(strata_geoms: dict, alloc: dict, crs, seed: int = 42, fields: gpd.GeoDataFrame | None = None):
    """strata_geoms: stratum name -> shapely (multi)polygon in a projected CRS."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, geom in strata_geoms.items():
        need = alloc.get(s, 0)
        if need <= 0 or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        from shapely.prepared import prep

        pg = prep(geom)
        got = 0
        while got < need:
            xs = rng.uniform(minx, maxx, need * 4)
            ys = rng.uniform(miny, maxy, need * 4)
            for x, y in zip(xs, ys):
                if pg.contains(Point(x, y)):
                    rows.append(dict(stratum=s, geometry=Point(x, y)))
                    got += 1
                    if got >= need:
                        break
    pts = gpd.GeoDataFrame(rows, crs=crs)
    pts.insert(0, "sample_id", np.arange(1, len(pts) + 1))
    if fields is not None and len(pts):
        j = gpd.sjoin(pts, fields[["field_id", "geometry"]], how="left", predicate="within")
        pts["field_id"] = j.groupby(level=0)["field_id"].first()
    ll = pts.to_crs(4326)
    pts["lon"] = ll.geometry.x.round(6)
    pts["lat"] = ll.geometry.y.round(6)
    pts["reference_crop"] = ""  # filled in by VGreen field staff
    return pts


def field_sheet(points: gpd.GeoDataFrame) -> pd.DataFrame:
    """Printable / CSV form for field staff (Google Maps link per point)."""
    df = points.drop(columns="geometry").copy()
    df["google_maps"] = [f"https://maps.google.com/?q={a},{b}" for a, b in zip(df.lat, df.lon)]
    return df
