"""VGreen crop acreage dashboard - entry point.

    python -m streamlit run app/streamlit_app.py

Navigation follows the user's tasks (docs/design/PRODUCT_RESEARCH_2026.md): Overview, Map, Acreage & supply,
Field check, Areas, About. The header bar under the navigation sets the context for every page: area, season,
newest satellite image, and the Export menu. Area and season live in the URL (?run=...&season=...).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
for p in (ROOT, APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="CropAcre: crop acreage for VGreen", page_icon=":material/agriculture:",
                   layout="wide")

from common import list_runs, load_json, mtime, run_dir, run_label  # noqa: E402
import croptype_view  # noqa: E402
import export  # noqa: E402
from viz import fmt_date  # noqa: E402

PAGES = {
    "overview": st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True,
                        help="The answer for the chosen area and season: crops and acres, key figures and the "
                             "season timeline."),
    "map": st.Page("app_pages/map.py", title="Map", icon=":material/map:",
                   help="Every field on one map. Switch layers (crops, confidence, growth groups, size, monthly "
                        "images), filter by crop and inspect a field."),
    "acreage": st.Page("app_pages/acreage.py", title="Acreage & supply", icon=":material/monitoring:",
                       help="Acres per crop: map count now, corrected with a 95 % range once the field check is in, "
                            "then the harvest supply forecast."),
    "check": st.Page("app_pages/field_check.py", title="Field check", icon=":material/fact_check:",
                     help="The sample points VGreen staff visit: a phone visit mode, the field sheet and upload."),
    "areas": st.Page("app_pages/areas.py", title="Areas", icon=":material/layers:",
                     help="Every processed area with its status. Open one, or add a new one."),
    "new": st.Page("app_pages/new_area.py", title="New area", icon=":material/add_location_alt:",
                   visibility="hidden",
                   help="Draw or pick a new area and run the whole pipeline on it from the browser."),
    "about": st.Page("app_pages/about.py", title="About", icon=":material/info:",
                     help="How CropAcre works, the measured evidence behind it, and the project documents."),
}
# Six top-level tasks (Material: 3-7 destinations). New area is opened from Areas.
page = st.navigation(list(PAGES.values()), position="top")

# ------------------------------------------------------------------ header bar: app · area · season · image · export
runs = list_runs()
if st.session_state.get("run") not in runs and st.query_params.get("run") not in runs:
    st.session_state.run = runs[-1] if runs else None

with st.container(horizontal=True, vertical_alignment="center", gap="small", key="appbar"):
    st.markdown("#### :material/agriculture: CropAcre", width="content")
    if runs:
        st.selectbox("Area", runs, key="run", format_func=run_label, label_visibility="collapsed", width=230,
                     bind="query-params", on_change=lambda: st.session_state.pop("season", None),
                     help="Each area is one place and one year processed by the pipeline. Add one under "
                          "Areas → New area.")
    rd = run_dir()
    loaded = croptype_view.load(rd) if rd is not None else None
    if loaded:
        names = [S["name"] for S in loaded[0]["seasons"]]
        if st.session_state.get("season") not in names:
            st.session_state.pop("season", None)
        st.segmented_control("Season", names, default=croptype_view.default_season(loaded[0])["name"],
                             key="season", required=True, label_visibility="collapsed", bind="query-params",
                             help="Rabi: winter crops (wheat, mustard). Kharif: summer crops (rice, cotton). "
                                  "Applies to every page.")
    if rd is not None:
        meta = load_json(str(rd / "s2_meta.json"), mtime(rd / "s2_meta.json")) or {}
        if meta.get("dates"):
            st.badge(f"Newest image {fmt_date(meta['dates'][-1])}", icon=":material/satellite_alt:", color="gray",
                     help=f"{len(meta['dates'])} cloud-free Sentinel-2 images from {fmt_date(meta['start'])} to "
                          f"{fmt_date(meta['end'])}.")
        st.space("stretch")
        with st.popover("Export", icon=":material/download:"):
            season = st.session_state.get("season")
            st.download_button("Area report (PDF)", lambda: export.pdf_report(rd, season),
                               f"cropacre_{rd.name}{'_' + season.split()[0].lower() if season else ''}.pdf",
                               mime="application/pdf", icon=":material/picture_as_pdf:", width="stretch",
                               on_click="ignore", help="One page: headline, key figures, crop map, acres by crop "
                                                       "and field-check status. Takes about half a minute.")
            st.download_button("Fields and crops (CSV)", lambda: export.fields_csv(rd), f"{rd.name}_fields.csv",
                               mime="text/csv", icon=":material/table:", width="stretch", on_click="ignore",
                               help="One row per field: acres, kanal, hectares, crop and confidence per season, "
                                    "coordinates and a Google Maps link.")
            st.download_button("Field boundaries (GeoJSON)", lambda: export.fields_geojson(rd),
                               f"{rd.name}_fields.geojson", mime="application/geo+json", icon=":material/polyline:",
                               width="stretch", on_click="ignore", help="Opens in QGIS, Google Earth or geojson.io.")
            if (rd / "reference_sample.csv").exists():
                st.download_button("Field-check sheet (CSV)", lambda: export.sample_sheet(rd),
                                   f"{rd.name}_field_check.csv", mime="text/csv", icon=":material/checklist:",
                                   width="stretch", on_click="ignore",
                                   help="The sample points with any crops recorded so far.")

page.run()
