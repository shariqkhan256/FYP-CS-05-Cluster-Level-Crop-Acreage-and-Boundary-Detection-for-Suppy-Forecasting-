import streamlit as st

from common import ROOT

st.title("Method & research", anchor=False)
st.caption("The literature study and the evidence measured in this project behind every design choice.")

with st.grid(4, gap="small"):
    st.metric("Global AI field model (FTW) here", "max p = 0.29", border=True, height="stretch",
              help="Fields of The World finds almost no fields in Pakistani Punjab (not in its training data), "
                   "so boundaries are delineated from our own Sentinel-2 time series.")
    st.metric("Area check: projection error", "0.057 %", border=True, height="stretch",
              help="UTM vs geodesic per field, fully explained by the UTM scale factor.")
    st.metric("Crop-type ground truth", "85,618 fields", border=True, height="stretch",
              help="Asian Development Bank crop-type survey of Pakistan, released by Ali et al. (2026), "
                   "79 districts including Mianwali.")
    st.metric("Acreage estimator", "Olofsson 2014", border=True, height="stretch",
              help="Stratified estimator with 95 % CI; reproduced exactly on the published example in the tests.")

docs = {"Crop identification (Module 2)": "CROP_IDENTIFICATION.md", "Whole project": "RESEARCH_ANALYSIS.md"}
for tab, name in zip(st.tabs(list(docs)), docs.values()):
    with tab, st.container(border=True):
        doc = ROOT / "docs" / "research" / name
        if doc.exists():
            st.markdown(doc.read_text(encoding="utf-8"))
        else:
            st.warning(f"docs/research/{name} not found.")
