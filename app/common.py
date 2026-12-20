"""Shared, cached data access for the dashboard pages."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def list_runs() -> list[str]:
    if not RUNS.exists():
        return []
    return sorted(p.name for p in RUNS.iterdir() if (p / "s2_meta.json").exists())


def run_dir() -> Path | None:
    name = st.session_state.get("run")
    return RUNS / name if name else None


def require_run() -> Path:
    rd = run_dir()
    if rd is None:
        st.warning("Run `python -m cropacre.pipeline --config configs/demo_mianwali.yaml` first.",
                   title="No pipeline run found", icon=":material/hourglass_empty:")
        st.stop()
    return rd


@st.cache_data(show_spinner=False)
def load_json(path: str, mt: float = 0.0) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_parquet(path: str, mt: float = 0.0) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_table(path: str, mt: float = 0.0) -> pd.DataFrame | None:
    """Field attributes without geometry (maps get geometry from viz.field_features)."""
    p = Path(path)
    if not p.exists():
        return None
    return pd.DataFrame(gpd.read_file(p, ignore_geometry=True))


@st.cache_data(show_spinner=False)
def load_geo(path: str, mt: float = 0.0) -> gpd.GeoDataFrame | None:
    p = Path(path)
    return gpd.read_file(p) if p.exists() else None


def run_files(rd: Path) -> dict:
    j = lambda n: load_json(str(rd / n), mtime(rd / n))  # noqa: E731
    return dict(meta=j("s2_meta.json"), cfg=j("config_used.json") or {}, crop=j("crop_results.json"),
                strata=j("strata.json"), estimate=j("acreage_estimate.json"))


@st.cache_data(show_spinner="Grouping fields…")
def _crop_bundle(rd: str, mt: float, k: int | None):
    from viz import crop_calendar, describe_groups

    rdp = Path(rd)
    fields = pd.DataFrame(gpd.read_file(rdp / "fields_crop.gpkg", ignore_geometry=True))
    series = pd.read_parquet(rdp / "series.parquet")
    if k is not None:
        from cropacre.crop.cluster import cluster_fields

        cl, _, _ = cluster_fields(pd.read_parquet(rdp / "features.parquet"), k=k)
        fields = fields.drop(columns="cluster").merge(cl.rename("cluster"), left_on="field_id",
                                                      right_index=True, how="left")
        fields["cluster"] = fields["cluster"].fillna(-1).astype(int)
    desc = describe_groups(fields, series)
    fields = fields.merge(desc[["group", "label", "pattern"]], left_on="cluster", right_on="group",
                          how="left").drop(columns="group")
    fields["label"] = fields["label"].fillna("Unassigned")
    fields["pattern"] = fields["pattern"].fillna("Too few clear observations")
    for c in ("NDVI_sos_day", "NDVI_peak_day", "NDVI_eos_day"):
        if c in fields:
            start = pd.Timestamp(json.loads((rdp / "s2_meta.json").read_text())["start"])
            fields[c.replace("_day", "_date")] = (start + pd.to_timedelta(fields[c], unit="D")).dt.strftime("%d %b")
    cal = crop_calendar(fields, series, desc)
    return fields, series, desc, cal


def crop_bundle(rd: Path):
    """Fields with crop-group labels, the index series, group descriptions and the crop calendar,
    for the k chosen in the sidebar (None = pipeline default)."""
    p = rd / "fields_crop.gpkg"
    if not p.exists():
        return None
    res = load_json(str(rd / "crop_results.json"), mtime(rd / "crop_results.json")) or {}
    k = st.session_state.get("k_groups")
    k_default = int(res.get("clustering", {}).get("k", 0)) or None
    return _crop_bundle(str(rd), mtime(p), None if (k is None or k == k_default) else int(k))
