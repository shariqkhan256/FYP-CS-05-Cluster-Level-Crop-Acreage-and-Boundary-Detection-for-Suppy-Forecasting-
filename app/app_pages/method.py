import streamlit as st

from common import ROOT, pipeline_steps, require_run
from viz import answer, note

rd = require_run()
steps = pipeline_steps(rd)
done = sum(d for _, d in steps)
answer("How CropAcre works, and the evidence behind it",
       [("menu_book", "Literature study and measured results"),
        ("task_alt", f"{done} of {len(steps)} pipeline steps done for this run")])

with st.container(border=True):
    st.subheader("Pipeline status for this run", anchor=False)
    with st.container(horizontal=True, gap="small"):
        for i, (name, ok) in enumerate(steps, 1):
            st.badge(f"{i}. {name}", icon=":material/check_circle:" if ok else ":material/schedule:",
                     color="green" if ok else "gray")
    note("Grey steps wait for VGreen's field checks.")

with st.grid(4, gap="small"):
    st.metric("Global AI field map score", "0.29 of 1", border=True, height="stretch",
              help="Fields of The World's highest field probability anywhere in this area. Pakistani Punjab is not in "
                   "its training data, so boundaries come from this project's own Sentinel-2 method.")
    st.metric("Projection area error", "0.057 %", border=True, height="stretch",
              help="Flat-map (UTM) against curved-Earth area per field, fully explained by the UTM scale factor.")
    st.metric("Surveyed fields used", "85,618", border=True, height="stretch",
              help="Asian Development Bank crop-type survey of Pakistan, released by Ali et al. (2026), "
                   "79 districts including Mianwali.")
    st.metric("Acreage method", "Olofsson 2014", border=True, height="stretch",
              help="Stratified estimator with a 95 % confidence interval; reproduced exactly on the published "
                   "example in the tests.")

docs = {"Crop identification (module 2)": "CROP_IDENTIFICATION.md", "Whole project": "RESEARCH_ANALYSIS.md",
        "Dashboard design": "../design/DESIGN_SYSTEM.md"}
choice = st.segmented_control("Document", list(docs), default=list(docs)[0], key="m_doc",
                              label_visibility="collapsed") or list(docs)[0]
with st.container(border=True):
    doc = ROOT / "docs" / "research" / docs[choice]
    if doc.exists():
        st.markdown(doc.read_text(encoding="utf-8"))
    else:
        st.warning(f"{doc.relative_to(ROOT)} not found.", icon=":material/description:")
