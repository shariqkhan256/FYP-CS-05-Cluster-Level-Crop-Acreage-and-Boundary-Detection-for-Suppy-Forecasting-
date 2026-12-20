"""End-to-end pipeline (CLI).

    python -m cropacre.pipeline --config configs/demo_mianwali.yaml            # all stages
    python -m cropacre.pipeline --config ... --stages ingest boundaries crop sample
    python -m cropacre.pipeline --config ... --stages estimate --reference runs/<name>/reference_sample_filled.csv

Stages and outputs (runs/<aoi.name>/):
  ingest      s2_cube.npz, s2_meta.json, ftw.npz, aef.npz          (Stage 1)
  boundaries  fields.gpkg, labels.npz, area_crosscheck.csv, rgb.png  (Module 1)
  crop        features.parquet, series.parquet, crop_results.json,
              fields_crop.gpkg                                       (Module 2)
  sample      reference_sample.gpkg/.csv  for VGreen field staff      (Module 3)
  estimate    acreage_estimate.json / .csv                            (Module 3)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import RunConfig, load_config


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- stage 1
def stage_ingest(cfg: RunConfig):
    from .data import sentinel2 as s2
    from .data import external

    rd = cfg.run_dir
    if (rd / "s2_cube.npz").exists():
        log("ingest: cached Sentinel-2 cube found")
        data = s2.load_cube(rd)
    else:
        data = s2.fetch_cube(cfg.aoi.bbox, cfg.season.start, cfg.season.end, cfg.season.resolution,
                             cfg.season.max_scene_cloud, cfg.season.min_clear_fraction, out_dir=rd, log=log,
                             min_days_between=cfg.season.min_days_between)
    grid = data["grid"]
    if cfg.boundary.use_ftw and not (rd / "ftw.npz").exists():
        try:
            ftw = external.ftw_probabilities(grid, cfg.boundary.ftw_year)
            if ftw is not None:
                np.savez_compressed(rd / "ftw.npz", field=ftw["field"], boundary=ftw["boundary"])
                log(f"ingest: FTW {cfg.boundary.ftw_year} tiles {ftw['tiles']}: max field prob "
                    f"{ftw['field'].max():.2f}, share > 0.5 = {(ftw['field'] > 0.5).mean():.4f}")
        except Exception as exc:
            log(f"ingest: FTW unavailable ({exc})")
    if cfg.crop.use_aef and cfg.crop.aef_year and not (rd / "aef.npz").exists():
        try:
            aef = external.aef_embeddings(grid, cfg.crop.aef_year)
            if aef is not None:
                np.savez_compressed(rd / "aef.npz", aef=aef.astype(np.float16))
                log(f"ingest: AlphaEarth {cfg.crop.aef_year} embeddings, valid share "
                    f"{np.isfinite(aef[0]).mean():.3f}")
            else:
                log(f"ingest: AlphaEarth {cfg.crop.aef_year} layer not published for this area yet "
                    "(annual layers appear after the year ends) - continuing with spectral features only")
        except Exception as exc:
            log(f"ingest: AlphaEarth unavailable ({exc})")
    return data


# ----------------------------------------------------------------------------- module 1
def stage_boundaries(cfg: RunConfig):
    from PIL import Image

    from .boundary.area import add_area_columns, area_crosscheck_summary
    from .boundary.segment import delineate
    from .data import sentinel2 as s2
    from .indices import compute_indices

    rd = cfg.run_dir
    data = s2.load_cube(rd)
    refl = s2.reflectance(data["cube"])
    ndvi = compute_indices(refl, ["NDVI"])["NDVI"]
    ftw_b = np.load(rd / "ftw.npz")["boundary"] if (rd / "ftw.npz").exists() else None
    res = delineate(refl, ndvi, data["dates"], data["grid"], cfg.boundary, ftw_b, log=log)
    fields = add_area_columns(res.fields)
    fields.to_file(rd / "fields.gpkg", driver="GPKG")
    np.savez_compressed(rd / "labels.npz", labels=res.labels, edge=res.edge.astype(np.float16),
                        cropland=res.cropland, transform=np.array(list(res.work_transform)[:6]),
                        upsample=cfg.boundary.upsample)
    summ = area_crosscheck_summary(fields)
    summ.to_csv(rd / "area_crosscheck.csv", index=False)
    Image.fromarray(s2.rgb_composite(data["cube"])).save(rd / "rgb.png")
    log(f"M1: {len(fields)} fields, {fields.acres.sum():.1f} acres delineated; "
        f"median field {fields.acres.median():.2f} ac")
    log("M1 area cross-check:\n" + summ.to_string(index=False))
    log(f"M1 per-field |diff| mean/p95 (%): {summ.attrs['per_field_abs_mean_p95_pct']}")
    return fields


# ----------------------------------------------------------------------------- module 2
def _load_labels(cfg: RunConfig, fields: gpd.GeoDataFrame) -> pd.Series | None:
    if not cfg.crop.labels_path:
        return None
    gt = gpd.read_file(cfg.crop.labels_path).to_crs(fields.crs)
    col = cfg.crop.label_column
    if gt.geom_type.isin(["Point", "MultiPoint"]).all():
        j = gpd.sjoin(gt[[col, "geometry"]], fields[["field_id", "geometry"]], predicate="within")
        lab = j.groupby("field_id")[col].agg(lambda s: s.mode().iloc[0])
    else:  # polygons: label the field with the largest overlap if >= 50 % of the field
        ov = gpd.overlay(fields[["field_id", "geometry"]], gt[[col, "geometry"]], how="intersection")
        ov["a"] = ov.area
        best = ov.sort_values("a").groupby("field_id").tail(1).set_index("field_id")
        share = best["a"] / fields.set_index("field_id").loc[best.index].area
        lab = best.loc[share >= 0.5, col]
    log(f"M2: {len(lab)} fields labelled from {cfg.crop.labels_path}: {lab.value_counts().to_dict()}")
    return lab


def stage_crop(cfg: RunConfig):
    from .crop import classify, cluster
    from .crop.features import build_field_features
    from .data import sentinel2 as s2

    rd = cfg.run_dir
    data = s2.load_cube(rd)
    refl = s2.reflectance(data["cube"])
    L = np.load(rd / "labels.npz")
    fields = gpd.read_file(rd / "fields.gpkg")
    aef = np.load(rd / "aef.npz")["aef"].astype(np.float32) if (rd / "aef.npz").exists() else None
    F, series, groups, _ = build_field_features(
        refl, data["dates"], cfg.season.start, cfg.season.end, L["labels"], int(L["upsample"]),
        fields.field_id.values, cfg.crop.regular_step_days, aef, log=log)
    F.to_parquet(rd / "features.parquet")
    series.to_parquet(rd / "series.parquet")
    (rd / "feature_groups.json").write_text(json.dumps(groups))

    results = {"n_fields": int(len(F))}
    cl, scores, k = cluster.cluster_fields(F, cfg.crop.n_clusters)
    results["clustering"] = dict(k=int(k), silhouette={int(a): round(float(b), 4) for a, b in scores.items()},
                                 sizes={int(a): int(b) for a, b in cl.value_counts().items()})
    log(f"M2: unsupervised clustering k={k} (silhouette {results['clustering']['silhouette']})")
    out = fields.merge(cl.rename("cluster"), left_on="field_id", right_index=True, how="left")
    # summary + phenology columns only; drop the regular time-series samples (NDVI_d000 ... NDVI_d360)
    ph_cols = [c for c in F if c.startswith(("NDVI_", "CIre_")) and not re.fullmatch(r".+_d\d{3}", c)]
    out = out.merge(F[ph_cols + ["n_clear_obs", "n_pure_pixels"]], left_on="field_id", right_index=True, how="left")

    labels = _load_labels(cfg, fields)
    if labels is not None and labels.nunique() >= 2:
        y_all = labels.astype(str)
        if cfg.crop.target_crop:
            y_all = np.where(y_all == cfg.crop.target_crop, cfg.crop.target_crop, "other")
            y_all = pd.Series(y_all, index=labels.index)
        Xl = F.loc[y_all.index]
        cen = fields.set_index("field_id").loc[y_all.index].geometry.centroid
        grp = classify.spatial_blocks(cen.x.values, cen.y.values, cfg.crop.spatial_block_m)
        abl = classify.feature_ablation(Xl, y_all.values, grp, groups, kinds=("rf", "lgbm"))
        abl.to_csv(rd / "feature_ablation.csv", index=False)
        log("M2 feature-set ablation (spatial CV):\n" + abl.to_string(index=False))
        best_cols = groups["broadband"] + groups["chlorophyll"] + groups["moisture"] + groups["phenology"] + groups["aef"]
        cv = classify.cross_validate(Xl[best_cols], y_all.values, grp, "rf")
        imp, top = classify.grouped_importance(Xl[best_cols], y_all.values, groups)
        _, proba = classify.fit_predict(Xl[best_cols], y_all.values, F[best_cols], "rf")
        pred = proba.idxmax(axis=1).rename("predicted_crop")
        out = out.merge(pred, left_on="field_id", right_index=True, how="left")
        out = out.merge(proba.add_prefix("p_"), left_on="field_id", right_index=True, how="left")
        out["label"] = out.field_id.map(y_all)
        results["supervised"] = dict(
            n_labelled=int(len(y_all)), classes=sorted(map(str, set(y_all))),
            overall_accuracy=float(cv["overall_accuracy"]), macro_f1=float(cv["macro_f1"]), kappa=float(cv["kappa"]),
            per_class=cv["per_class"].to_dict(orient="records"),
            confusion=cv["confusion"].to_dict(), group_importance=imp.to_dict(orient="records"),
            top_features=top.round(5).to_dict())
    out.to_file(rd / "fields_crop.gpkg", driver="GPKG")
    (rd / "crop_results.json").write_text(json.dumps(results, indent=2, default=str))
    return out


# ----------------------------------------------------------------------------- module 3
def strata_for(cfg: RunConfig, fields: gpd.GeoDataFrame) -> tuple[dict, dict]:
    """Strata covering the WHOLE AOI: map classes of fields + 'non_field' remainder."""
    from shapely.geometry import box

    from .data.sentinel2 import load_cube

    grid = load_cube(cfg.run_dir)["grid"]
    aoi = box(*grid.bounds)
    if "predicted_crop" in fields and fields["predicted_crop"].notna().any():
        key = fields["predicted_crop"].fillna("unclassified").astype(str)
    else:
        key = "cluster_" + fields["cluster"].fillna(-1).astype(int).astype(str)
    geoms = {k: g.geometry.union_all() for k, g in fields.assign(_k=key).groupby("_k")}
    all_fields = fields.geometry.union_all()
    geoms["non_field"] = aoi.difference(all_fields)
    areas = {k: float(g.area) for k, g in geoms.items()}
    return geoms, areas


def stage_sample(cfg: RunConfig, n_total: int | None = None, min_per_stratum: int = 30):
    from .acreage.sampling import allocate, cochran_sample_size, field_sheet, sample_points

    rd = cfg.run_dir
    fields = gpd.read_file(rd / "fields_crop.gpkg")
    geoms, areas = strata_for(cfg, fields)
    A = sum(areas.values())
    W = {k: v / A for k, v in areas.items()}
    if n_total is None:  # conservative conjecture U = 0.80 everywhere (Olofsson 2014 suggest 0.7-0.9)
        n_total = cochran_sample_size(W, {k: 0.80 for k in W}, target_se_overall=0.025)
    alloc = allocate(n_total, W, min_per_stratum)
    pts = sample_points(geoms, alloc, fields.crs, fields=fields)
    pts.to_file(rd / "reference_sample.gpkg", driver="GPKG")
    field_sheet(pts).to_csv(rd / "reference_sample.csv", index=False)
    (rd / "strata.json").write_text(json.dumps(dict(areas_m2=areas, allocation=alloc), indent=2))
    log(f"M3: reference sample of {len(pts)} points over {len(alloc)} strata -> reference_sample.csv")
    return pts


def stage_estimate(cfg: RunConfig, reference_csv: str):
    from .acreage.estimator import stratified_area_estimate

    rd = cfg.run_dir
    strata = json.loads((rd / "strata.json").read_text())
    ref = pd.read_csv(reference_csv)
    ref = ref[ref["reference_crop"].notna() & (ref["reference_crop"].astype(str).str.strip() != "")]
    est = stratified_area_estimate(ref["stratum"].values, ref["reference_crop"].astype(str).values,
                                   strata["areas_m2"])
    summ = est.summary("acres")
    summ.to_csv(rd / "acreage_estimate.csv")
    (rd / "acreage_estimate.json").write_text(json.dumps(dict(
        n_reference=int(len(ref)), overall_accuracy=est.overall_accuracy, overall_se=est.overall_se,
        table=summ.reset_index().to_dict(orient="records")), indent=2, default=float))
    log("M3 error-adjusted area (acres):\n" + summ.round(2).to_string())
    return est


STAGES = ["ingest", "boundaries", "crop", "sample"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="cropacre FYP pipeline")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", nargs="+", default=STAGES,
                    choices=STAGES + ["estimate"])
    ap.add_argument("--reference", help="filled reference_sample.csv for the estimate stage")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.run_dir / "config_used.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    for st in a.stages:
        log(f"===== stage: {st} =====")
        if st == "ingest":
            stage_ingest(cfg)
        elif st == "boundaries":
            stage_boundaries(cfg)
        elif st == "crop":
            stage_crop(cfg)
        elif st == "sample":
            stage_sample(cfg)
        elif st == "estimate":
            if not a.reference:
                sys.exit("--reference is required for the estimate stage")
            stage_estimate(cfg, a.reference)


if __name__ == "__main__":
    main()
