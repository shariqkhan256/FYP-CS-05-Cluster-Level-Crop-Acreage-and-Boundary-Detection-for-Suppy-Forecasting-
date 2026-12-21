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
    """Areas the pages can show: the field map exists and no pipeline run is still writing to them."""
    if not RUNS.exists():
        return []
    from jobs import is_running

    return sorted(p.name for p in RUNS.iterdir()
                  if (p / "s2_meta.json").exists() and (p / "fields_crop.gpkg").exists() and not is_running(p.name))


def run_label(name: str) -> str:
    """'demo_mianwali_2026' -> 'Mianwali 2026 (demo)'; 'bhakkar_canal_2026' -> 'Bhakkar Canal 2026'."""
    parts = name.split("_")
    demo = parts[0] == "demo"
    words = " ".join(w.capitalize() for w in parts[1 if demo else 0:])
    return words + (" (demo)" if demo else "")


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
    k = st.session_state.get("k_chosen")
    k_default = int(res.get("clustering", {}).get("k", 0)) or None
    return _crop_bundle(str(rd), mtime(p), None if (k is None or k == k_default) else int(k))


def pipeline_steps(rd: Path) -> list[tuple[str, bool]]:
    """Which pipeline outputs exist for this run (shown on the Method page)."""
    crop = load_json(str(rd / "crop_results.json"), mtime(rd / "crop_results.json")) or {}
    return [
        ("Satellite images", (rd / "s2_cube.npz").exists()),
        ("Field boundaries", (rd / "fields.gpkg").exists()),
        ("Growth-pattern groups", (rd / "fields_crop.gpkg").exists()),
        ("Crop types", (rd / "croptype.json").exists() or bool(crop.get("supervised"))),
        ("Field-check sample", (rd / "reference_sample.csv").exists()),
        ("Error-adjusted acreage", (rd / "acreage_estimate.json").exists()),
    ]


def k_control(rd: Path):
    """Crop-groups slider. Its value is copied to a plain session key so it still applies on pages
    where the slider is not shown (Streamlit drops a widget's state when the widget is not rendered)."""
    res = load_json(str(rd / "crop_results.json"), mtime(rd / "crop_results.json")) or {}
    k_default = int(res.get("clustering", {}).get("k", 2))
    st.session_state.setdefault("k_chosen", k_default)
    st.session_state.k_slider = st.session_state.k_chosen
    st.slider("Number of groups", 2, 8, key="k_slider",
              on_change=lambda: st.session_state.update(k_chosen=st.session_state.k_slider),
              help=f"Fields are grouped by the shape of their growth curve. The statistical default is "
                   f"{k_default} groups (best silhouette score); more groups split patterns further, for "
                   "example early against late sowing. Applies to every page.")
