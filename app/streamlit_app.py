"""VGreen crop acreage dashboard - entry point.

    python -m streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
for p in (ROOT, APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

from common import list_runs, load_json, mtime, run_dir  # noqa: E402

st.set_page_config(page_title="CropAcre · cluster crop acreage", page_icon=":material/agriculture:",
                   layout="wide")

runs = list_runs()
if "run" not in st.session_state:
    st.session_state.run = runs[-1] if runs else None

with st.sidebar:
    st.markdown("### :material/agriculture: CropAcre")
    st.caption("Cluster-level crop acreage & boundary detection · FYP CS-05 · Namal University × VGreen")
    st.selectbox("Pipeline run", runs, key="run", help="One run = one cluster + one season, produced by "
                                                       "`python -m cropacre.pipeline`.")
    rd = run_dir()
    if rd is not None:
        meta = load_json(str(rd / "s2_meta.json"), mtime(rd / "s2_meta.json")) or {}
        crop = load_json(str(rd / "crop_results.json"), mtime(rd / "crop_results.json")) or {}
        k_default = int(crop.get("clustering", {}).get("k", 2))
        if "k_groups" not in st.session_state:
            st.session_state.k_groups = k_default
        st.slider("Crop groups (k)", 2, 8, key="k_groups",
                  help=f"Number of crop groups the fields are clustered into. The pipeline's statistical "
                       f"default is k = {k_default} (best silhouette score); raise it to split cropping "
                       "patterns further (for example early vs late sowing). Applies to every page.")
        with st.container(border=True):
            st.markdown("**Run**")
            st.caption(f":material/calendar_month: {meta.get('start', '?')} → {meta.get('end', '?')}  \n"
                       f":material/satellite_alt: Sentinel-2 L2A, {len(meta.get('dates', []))} clear dates  \n"
                       f":material/update: latest image {(meta.get('dates') or ['?'])[-1]}  \n"
                       f":material/crop_free: {meta.get('grid', {}).get('width', '?')} × "
                       f"{meta.get('grid', {}).get('height', '?')} px at 10 m")
        steps = [
            ("Satellite data", (rd / "s2_cube.npz").exists()),
            ("Field boundaries", (rd / "fields.gpkg").exists()),
            ("Crop groups", (rd / "fields_crop.gpkg").exists()),
            ("Crop types", (rd / "croptype.json").exists() or bool(crop.get("supervised"))),
            ("Field-check sample", (rd / "reference_sample.csv").exists()),
            ("Adjusted acreage", (rd / "acreage_estimate.json").exists()),
        ]
        with st.container(border=True):
            st.markdown("**Pipeline progress**")
            st.progress(sum(d for _, d in steps) / len(steps))
            st.caption("  \n".join(
                f":{'green' if d else 'gray'}[{':material/check_circle:' if d else ':material/pending:'}] {n}"
                for n, d in steps))
            if not all(d for _, d in steps):
                st.caption("Grey steps wait for VGreen ground truth.")

page = st.navigation(
    {
        "": [
            st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
            st.Page("app_pages/season.py", title="Season timelapse", icon=":material/calendar_month:"),
        ],
        "Modules": [
            st.Page("app_pages/boundaries.py", title="1 · Field boundaries", icon=":material/grid_on:"),
            st.Page("app_pages/crop_id.py", title="2 · Crop identification", icon=":material/eco:"),
            st.Page("app_pages/acreage.py", title="3 · Acreage & supply", icon=":material/monitoring:"),
        ],
        "Project": [
            st.Page("app_pages/method.py", title="Method & research", icon=":material/menu_book:"),
        ],
    },
    position="top",
)
page.run()
