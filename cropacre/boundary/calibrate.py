"""Module 1d - Calibrate segmentation parameters against reference field polygons.

The merge thresholds trade over- vs under-segmentation, and the right values
depend on the cluster's field sizes, cropping pattern and how visible bunds are
at 10 m. On a synthetic test scene, changing the profile-merge threshold from
0.06 to 0.03 moved object mIoU from 0.55 to 0.74, so these must be tuned on
real reference polygons (digitised in QGIS on drone / high-resolution imagery,
or VGreen-surveyed plots) covering a small part of the cluster, and then
applied to the whole cluster.

    python -m cropacre.boundary.calibrate --config configs/x.yaml --reference ref_fields.geojson
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd

from ..config import BoundaryConfig, load_config
from .evaluate import evaluate_boundaries
from .segment import delineate


def grid_search(refl, ndvi, dates, grid, base: BoundaryConfig, reference: gpd.GeoDataFrame,
                ftw_boundary=None, methods=("watershed", "slic", "felzenszwalb"),
                profile_dist=(0.02, 0.03, 0.045, 0.06), edge_max=(0.2, 0.3, 0.4), log=print) -> pd.DataFrame:
    rows = []
    for method, pd_, em in itertools.product(methods, profile_dist, edge_max):
        cfg = replace(base, method=method, merge_profile_distance=pd_, merge_edge_max=em)
        res = delineate(refl, ndvi, dates, grid, cfg, ftw_boundary, log=lambda *_: None)
        m = evaluate_boundaries(res.fields, reference)
        rows.append(dict(method=method, merge_profile_distance=pd_, merge_edge_max=em,
                         **{k: v for k, v in m.items() if k != "per_reference"}))
        log(f"{method:12s} d={pd_:.3f} e={em:.2f} mIoU={m['object_miou']:.3f} det={m['detection_rate']:.3f}")
    df = pd.DataFrame(rows)
    df["score"] = df["object_miou"] + df["detection_rate"] - 0.5 * df["under_segmented_share"].fillna(0)
    return df.sort_values("score", ascending=False)


def main(argv=None):
    from ..data import sentinel2 as s2
    from ..indices import compute_indices

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--reference", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    data = s2.load_cube(cfg.run_dir)
    refl = s2.reflectance(data["cube"])
    ndvi = compute_indices(refl, ["NDVI"])["NDVI"]
    ref = gpd.read_file(a.reference)
    ftw = cfg.run_dir / "ftw.npz"
    fb = np.load(ftw)["boundary"] if ftw.exists() and cfg.boundary.use_ftw else None
    df = grid_search(refl, ndvi, data["dates"], data["grid"], cfg.boundary, ref, fb)
    out = cfg.run_dir / "boundary_calibration.csv"
    df.to_csv(out, index=False)
    print(df.head(10).to_string(index=False))
    print(f"-> {out}. Copy the best parameters into the config's `boundary:` section.")


if __name__ == "__main__":
    main()
