import streamlit as st

from common import ROOT

st.title("Method & research", anchor=False)
st.caption("The literature study and the evidence measured in this project behind every design choice. "
           "Source: docs/research/RESEARCH_ANALYSIS.md")

with st.grid(4, gap="small"):
    st.metric("Global AI field model (FTW) here", "max p = 0.29", border=True, height="stretch",
              help="Fields of The World finds almost no fields in Pakistani Punjab (not in its training data), "
                   "so boundaries are delineated from our own Sentinel-2 time series.")
    st.metric("Area check: projection error", "0.057 %", border=True, height="stretch",
              help="UTM vs geodesic per field, fully explained by the UTM scale factor.")
    st.metric("Red-edge accuracy gain (literature)", "+1.6 to +3 %", border=True, height="stretch",
              help="Chlorophyll-sensitive red-edge bands/indices vs broadband only (GF-6, oasis tomato studies).")
    st.metric("Acreage estimator", "Olofsson 2014", border=True, height="stretch",
              help="Stratified estimator with 95 % CI; reproduced exactly on the published example in the tests.")

doc = ROOT / "docs" / "research" / "RESEARCH_ANALYSIS.md"
with st.container(border=True):
    if doc.exists():
        st.markdown(doc.read_text(encoding="utf-8"))
    else:
        st.warning("docs/research/RESEARCH_ANALYSIS.md not found.")
