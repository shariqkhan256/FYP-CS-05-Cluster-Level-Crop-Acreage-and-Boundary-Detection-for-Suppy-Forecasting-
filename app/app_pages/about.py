"""About: how CropAcre works, the measured evidence behind it (crop model, field boundaries) and the project
documents. Evidence for the FYP report lives here rather than on the daily pages."""

import altair as alt
import numpy as np
import streamlit as st

from common import ROOT, load_table, mtime, pipeline_steps, run_dir, run_label
import croptype_view
from viz import BLUES, CROP_COLORS, STATUS_COLORS, TOKENS, answer, empty_state, note

answer("How CropAcre works, and the evidence behind it",
       [("school", "FYP CS-05, Namal University, with VGreen"), ("menu_book", "Literature study and measured results")])
part = st.segmented_control("Part", ["How it works", "Crop model evidence", "Field boundaries", "Documents"],
                            default="How it works", key="about_part", required=True, label_visibility="collapsed",
                            bind="query-params")
rd = run_dir()

if part == "How it works":
    with st.container(border=True):
        st.subheader("From satellite images to acres", anchor=False)
        st.markdown(
            "1. **Satellite images.** Every cloud-free Sentinel-2 image of the area for the year (10 m pixels, "
            "13 bands, every 5 days).  \n"
            "2. **Field boundaries.** Edges that stay sharp through the year separate fields; no labels needed.  \n"
            "3. **Growth-pattern groups.** Fields grouped by the shape of their greenness curve.  \n"
            "4. **Crop types.** A model trained on 85,618 ground-surveyed fields across Pakistan (LightGBM averaged "
            "with a small temporal CNN) names each field's crop, with how sure it is and what else it could be.  \n"
            "5. **Field check.** A random sample of points, spread over the map's crops, that VGreen staff visit.  \n"
            "6. **Corrected acres and supply.** The checks correct the map's acres with a 95 % range "
            "(Olofsson et al. 2014); VGreen's harvest days and yields turn them into a weekly supply forecast.")
        if rd is not None:
            st.markdown(f"**Status for {run_label(rd.name)}**")
            with st.container(horizontal=True, gap="small"):
                for i, (name, ok) in enumerate(pipeline_steps(rd), 1):
                    st.badge(f"{i}. {name}", icon=":material/check_circle:" if ok else ":material/schedule:",
                             color="green" if ok else "gray")
    with st.grid(4, gap="small"):
        st.metric("Surveyed fields used", "85,618", border=True, height="stretch",
                  help="Asian Development Bank crop-type survey of Pakistan, released by Ali et al. (2026), 79 "
                       "districts including Mianwali.")
        st.metric("Global AI field map score here", "0.29 of 1", border=True, height="stretch",
                  help="Fields of The World's highest field probability anywhere in the demo area. Pakistani Punjab is "
                       "not in its training data, so boundaries come from this project's own method.")
        st.metric("Projection area error", "0.057 %", border=True, height="stretch",
                  help="Flat-map (UTM) against curved-Earth area per field, fully explained by the UTM scale factor.")
        st.metric("Acreage method", "Olofsson 2014", border=True, height="stretch",
                  help="Stratified estimator with a 95 % confidence interval; reproduced exactly on the published "
                       "example in the tests.")

elif part == "Crop model evidence":
    cur = croptype_view.current(rd) if rd is not None else None
    if not cur:
        empty_state("No crop-type model for this area", "The evidence comes from the crop-type step's model report. "
                    "Pick an area with crop types in the header, or run the step for this one.", icon="eco",
                    page="app_pages/areas.py", label="Open Areas")
        st.stop()
    summ, preds, S = cur
    fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
    P = croptype_view.with_class(preds[S["key"]], fields)
    crops = [c for c in croptype_view.acres_by_class(P).index if c in CROP_COLORS]
    colors = {**CROP_COLORS, **STATUS_COLORS}
    with st.container(border=True):
        st.subheader(f"Do these fields grow like the surveyed ones? ({S['name']})", anchor=False)
        croptype_view.signature_chart(P, S, crops, colors)
    croptype_view.accuracy_section(S, colors)

elif part == "Field boundaries":
    fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg")) if rd is not None else None
    if fields is None:
        empty_state("No field boundaries for this area", "Pick an area with mapped fields in the header.",
                    icon="grid_on", page="app_pages/areas.py", label="Open Areas")
        st.stop()
    with st.container(border=True):
        st.subheader("Field-size error from counting pixels", anchor=False)
        err = fields[["acres", "raster_vs_geodesic_pct"]].assign(abs_err=lambda d: d.raster_vs_geodesic_pct.abs())
        sc = alt.Chart(err).mark_circle(size=14, opacity=0.35, color=BLUES[4]).encode(
            x=alt.X("acres:Q", scale=alt.Scale(type="log"), title="Field size (acres, log scale)"),
            y=alt.Y("abs_err:Q", title="Pixel-count error (%)", axis=alt.Axis(gridColor=TOKENS["grid"])),
            tooltip=[alt.Tooltip("acres:Q", format=".2f", title="Acres"),
                     alt.Tooltip("abs_err:Q", format=".1f", title="Error %")])
        st.altair_chart(sc.properties(height=240), alt="Per-field pixel-count area error against field size")
        note(f"Counting 10 m pixels is off by {fields.raster_vs_geodesic_pct.abs().mean():.1f} % on average, less for "
             "larger fields: border pixels are only partly inside. That is why acres come from the field outline.")
    if (rd / "ftw.npz").exists():
        with st.container(border=True):
            st.subheader("Why not a global AI field map? (Fields of The World)", anchor=False)
            ftw = np.load(rd / "ftw.npz")
            st.markdown(
                f"The Fields of The World 2025 global field map gives this area a field probability of at most "
                f"**{float(ftw['field'].max()):.2f}**: **{(ftw['field'] > 0.5).mean():.2%}** of pixels pass its 0.5 "
                "threshold, so it finds almost no fields here, because Pakistan is not in its training data. Its "
                "*boundary* channel still follows real field edges, so the pipeline uses it only as a down-weighted "
                "edge cue.")
    note("To score the boundaries against fields VGreen has traced or walked, upload them under Field check → Upload.")

else:
    docs = {"Literature review 2022–2026": "research/LITERATURE_REVIEW_2026.md",
            "Crop identification": "research/CROP_IDENTIFICATION.md",
            "Research analysis": "research/RESEARCH_ANALYSIS.md",
            "Dashboard design research": "design/PRODUCT_RESEARCH_2026.md",
            "Design system": "design/DESIGN_SYSTEM.md"}
    choice = st.selectbox("Document", list(docs), key="about_doc")
    with st.container(border=True):
        doc = ROOT / "docs" / docs[choice]
        if doc.exists():
            st.markdown(doc.read_text(encoding="utf-8"))
        else:
            st.warning(f"{doc.relative_to(ROOT)} is missing from this copy of the project.",
                       icon=":material/description:")
