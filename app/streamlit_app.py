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

st.set_page_config(page_title="CropAcre: crop acreage for VGreen", page_icon=":material/agriculture:",
                   layout="wide")

from viz import fmt_date, note  # noqa: E402

runs = list_runs()
if "run" not in st.session_state:
    st.session_state.run = runs[-1] if runs else None


def run_label(name: str) -> str:
    """'demo_mianwali_2026' -> 'Mianwali 2026 (demo)'."""
    parts = name.split("_")
    demo = parts[0] == "demo"
    words = " ".join(w.capitalize() for w in parts[1 if demo else 0:])
    return words + (" (demo)" if demo else "")


with st.sidebar:
    st.markdown("### :material/agriculture: CropAcre")
    st.selectbox("Area and season", runs, key="run", format_func=run_label,
                 help="Each entry is one area and one year processed by the pipeline "
                      "(`python -m cropacre.pipeline --config <file>`).")
    rd = run_dir()
    if rd is not None:
        meta = load_json(str(rd / "s2_meta.json"), mtime(rd / "s2_meta.json")) or {}
        dates = meta.get("dates") or []
        with st.container(border=True, gap="small"):
            st.markdown("**About this run**")
            note(f":material/calendar_month: {fmt_date(meta['start'])} to {fmt_date(meta['end'])}"
                 if meta.get("start") else "No dates")
            if dates:
                note(f":material/satellite_alt: {len(dates)} cloud-free Sentinel-2 images, "
                     f"newest {fmt_date(dates[-1])}")
            note(":material/info: Acres are map counts until VGreen's field checks are in.")
    note("FYP CS-05, Namal University, for VGreen")

page = st.navigation(
    {
        "": [
            st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
            st.Page("app_pages/season.py", title="Season", icon=":material/calendar_month:"),
        ],
        "Results": [
            st.Page("app_pages/boundaries.py", title="Fields", icon=":material/grid_on:"),
            st.Page("app_pages/crop_id.py", title="Crops", icon=":material/eco:"),
            st.Page("app_pages/acreage.py", title="Acreage & supply", icon=":material/monitoring:"),
        ],
        "Project": [
            st.Page("app_pages/method.py", title="Method & research", icon=":material/menu_book:"),
        ],
    },
    position="top",
)
page.run()
