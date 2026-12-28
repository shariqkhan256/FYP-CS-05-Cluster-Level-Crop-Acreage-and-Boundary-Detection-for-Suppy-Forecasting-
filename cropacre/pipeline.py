"""End-to-end pipeline (CLI).

    python -m cropacre.pipeline --config configs/demo_mianwali.yaml            # all stages
    python -m cropacre.pipeline --config ... --stages ingest boundaries crop sample
    python -m cropacre.pipeline --config ... --stages estimate --reference runs/<name>/reference_sample_filled.csv

Stages and outputs (runs/<aoi.name>/):
  ingest      s2_cube.npz, s2_meta.json, ftw.npz, aef.npz          (Stage 1)
  boundaries  fields.gpkg, labels.npz, area_crosscheck.csv, rgb.png  (Module 1)
  crop        features.parquet, series.parquet, crop_results.json,
              fields_crop.gpkg                                       (Module 2a: cropping-pattern groups)
  croptype    composites_<season>.npz, croptype_<season>.parquet,
              croptype.json; crop columns in fields_crop.gpkg       (Module 2b: crop types)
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


# ----------------------------------------------------------------------------- module 2b
def croptype_seasons(cfg: RunConfig) -> list[tuple[str, int]]:
    """Survey seasons whose whole window lies inside the run's season (and in the past)."""
    from .crop.croptype import SEASONS, season_window

    if cfg.crop.croptype_seasons:
        return [(s.split(":")[0].lower(), int(s.split(":")[1])) for s in cfg.crop.croptype_seasons]
    y = int(cfg.season.end[:4])
    today = time.strftime("%Y-%m-%d")
    out = []
    for season in SEASONS:
        start, end = season_window(season, y)
        if end <= cfg.season.end and end < today:
            out.append((season, y))
    return out


def _fill_months(X: np.ndarray, counts: np.ndarray, min_pixels: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation over months with no clear pixel (as the survey preprocessing did);
    returns filled X and the number of observed months per field."""
    X = X.copy()
    obs = counts >= min_pixels
    X[~obs] = np.nan
    T = X.shape[1]
    t = np.arange(T)
    for i in np.where((~obs).any(1) & obs.any(1))[0]:
        o = obs[i]
        for c in range(X.shape[2]):
            X[i, :, c] = np.interp(t, t[o], X[i, o, c])
    return X, obs.sum(1)


def build_season_composites(cfg: RunConfig) -> dict:
    """Download monthly composites of every crop-type season and reduce them to per-field
    features (cached in composites_<season><year>.npz). Returns {key: npz path}."""
    from .crop import croptype as ct
    from .crop.features import native_label_map
    from .data import sentinel2 as s2
    from .data.composites import IDX_NDVI, field_stats, monthly_composites

    rd = cfg.run_dir
    meta = json.loads((rd / "s2_meta.json").read_text())
    grid = s2.Grid.from_json(meta["grid"])
    L = np.load(rd / "labels.npz")
    lab10 = native_label_map(L["labels"], int(L["upsample"]), pure=False)
    fid = gpd.read_file(rd / "fields.gpkg", ignore_geometry=True).field_id.values.astype(int)
    out = {}
    for season, year in croptype_seasons(cfg):
        key = f"{season}{year}"
        comp_path = rd / f"composites_{key}.npz"
        out[key] = comp_path
        if comp_path.exists() and np.array_equal(np.load(comp_path)["fid"], fid):
            continue
        start, end = ct.season_window(season, year)
        log(f"M2b: monthly composites for {ct.season_name(season, year)} ({start} .. {end})")
        c = monthly_composites(meta["bbox"], grid, start, end, log=log, cache_dir=rd / ".band_cache")
        X, counts = field_stats(lab10, c["data"], fid)
        np.savez_compressed(comp_path, X=X, counts=counts, months=c["months"], fid=fid,
                            ndvi=c["data"][:, IDX_NDVI].astype(np.float16), n_obs=c["n_obs"],
                            scenes=json.dumps(c["scenes"]))
    return out


def stage_croptype(cfg: RunConfig):
    from .crop import croptype as ct

    rd = cfg.run_dir
    seasons = croptype_seasons(cfg)
    if not cfg.crop.croptype or not seasons:
        log("M2b: crop-type identification skipped (disabled or no complete Rabi/Kharif window in the run)")
        return None
    paths = build_season_composites(cfg)
    fields = gpd.read_file(rd / "fields_crop.gpkg")
    fid = fields.field_id.values.astype(int)
    cache = Path(cfg.crop.reference_cache)
    summary = dict(citation=ct.CITATION, feature_set=cfg.crop.croptype_feature_set, seasons=[])
    for season, year in seasons:
        key = f"{season}{year}"
        start, end = ct.season_window(season, year)
        z = np.load(paths[key])
        assert np.array_equal(z["fid"], fid), "fields changed since the composites were built"
        X, counts, months = z["X"], z["counts"], list(z["months"])
        Xf, n_obs_months = _fill_months(X, counts)
        model = ct.get_model(cache, season, cfg.crop.croptype_feature_set, cfg.aoi.district, log=log)
        ok = n_obs_months >= 4
        pred = pd.DataFrame({"field_id": fid, "months_observed": n_obs_months})
        res = model.predict(np.nan_to_num(Xf[ok]))
        res.index = np.where(ok)[0]
        pred = pred.join(res)
        pred.loc[~ok, "status"] = "no_data"
        for t in range(Xf.shape[1]):
            pred[f"NDVI_m{t}"] = Xf[:, t, ct.IDX["NDVI"]]
        chl = ct.chlorophyll_indices({b: Xf[:, :, ct.IDX[b]] for b in ("B3", "B4", "B5", "B6", "B7", "B8", "B8A")})
        for t in range(Xf.shape[1]):
            pred[f"CIre_m{t}"] = chl["CIre"][:, t]
        pred.to_parquet(rd / f"croptype_{key}.parquet")

        acres = fields.set_index("field_id")["acres"].reindex(fid).values
        pred["acres"] = acres
        mapped = pred[pred.status == "ok"].groupby("crop")["acres"].agg(["sum", "size"])
        by_status = pred.groupby("status")["acres"].agg(["sum", "size"])
        rep = {k: v for k, v in model.report.items()}
        abl = cache / "models" / f"ablation_{season}.csv"
        if abl.exists():
            rep["ablation"] = pd.read_csv(abl).to_dict(orient="records")
        bench = cache / "models" / f"benchmark_{season}.csv"
        if bench.exists():
            rep["benchmark"] = pd.read_csv(bench).to_dict(orient="records")
        summary["seasons"].append(dict(
            key=key, season=season, year=year, name=ct.season_name(season, year), start=start, end=end,
            months=[str(m) for m in months], classes=model.classes,
            mapped_acres={k: float(v) for k, v in mapped["sum"].items()},
            mapped_fields={k: int(v) for k, v in mapped["size"].items()},
            status_acres={k: float(v) for k, v in by_status["sum"].items()},
            status_fields={k: int(v) for k, v in by_status["size"].items()},
            conformal_threshold=model.conformal_thr, fallow_peak_ndvi=model.fallow_ndvi, model=rep))
        log(f"M2b: {ct.season_name(season, year)} mapped acres " +
            ", ".join(f"{k} {v:.0f}" for k, v in mapped["sum"].sort_values(ascending=False).items()) +
            " | " + ", ".join(f"{k} {int(v)} fields" for k, v in by_status["size"].items()))
        fields[f"{key}_crop"] = fields.field_id.map(pred.set_index("field_id")["crop"])
        fields[f"{key}_confidence"] = fields.field_id.map(pred.set_index("field_id")["confidence"])
        fields[f"{key}_status"] = fields.field_id.map(pred.set_index("field_id")["status"])

    map_key = cfg.crop.map_season or summary["seasons"][-1]["key"]
    summary["map_season"] = map_key
    if f"{map_key}_crop" in fields:
        crop = pd.Series(np.where(fields[f"{map_key}_status"] == "ok", fields[f"{map_key}_crop"],
                                  "Other or not cropped"), index=fields.index)
        # every stratum costs >= 30 field checks, so crops with a tiny mapped area join "Other"
        share = fields.groupby(crop)["acres"].sum() / fields["acres"].sum()
        small = [c for c, v in share.items() if v < cfg.crop.min_stratum_share and c != "Other or not cropped"]
        fields["predicted_crop"] = crop.where(~crop.isin(small), "Other or not cropped")
        log(f"M2b: acreage strata will follow the {map_key} crop map"
            + (f" ({', '.join(small)} < {cfg.crop.min_stratum_share:.0%} of area -> 'Other or not cropped')"
               if small else ""))
    fields.to_file(rd / "fields_crop.gpkg", driver="GPKG")
    (rd / "croptype.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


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


STAGES = ["ingest", "boundaries", "crop", "croptype", "sample"]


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
    from .data.sentinel2 import keep_awake

    with keep_awake():
        _run_stages(cfg, a)


def _run_stages(cfg, a):
    for st in a.stages:
        log(f"===== stage: {st} =====")
        if st == "ingest":
            stage_ingest(cfg)
        elif st == "boundaries":
            stage_boundaries(cfg)
        elif st == "crop":
            stage_crop(cfg)
        elif st == "croptype":
            stage_croptype(cfg)
        elif st == "sample":
            stage_sample(cfg)
        elif st == "estimate":
            if not a.reference:
                sys.exit("--reference is required for the estimate stage")
            stage_estimate(cfg, a.reference)


if __name__ == "__main__":
    main()
