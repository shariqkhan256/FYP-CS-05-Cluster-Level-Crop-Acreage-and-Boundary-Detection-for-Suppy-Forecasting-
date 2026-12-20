import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, load_table, mtime, require_run, run_files
from viz import (GREENS, calendar_chart, field_map, fill_by_category, legend, profile_chart, ramp_legend,
                 season_products)

rd = require_run()
rf = run_files(rd)
meta, cfg = rf["meta"], rf["cfg"]
bundle = crop_bundle(rd)

st.title("Cluster crop acreage", anchor=False)
aoi = cfg.get("aoi", {})
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(f":material/location_on: {aoi.get('description', rd.name)}")
    st.badge(f"Season {meta['start'][:4]}", icon=":material/calendar_month:", color="green")
    st.badge(f"{len(meta['dates'])} clear Sentinel-2 dates", icon=":material/satellite_alt:", color="blue")
    latest = pd.Timestamp(meta["dates"][-1])
    st.badge(f"Latest image {latest:%d %b %Y}", icon=":material/update:", color="violet",
             help="Newest cloud-free Sentinel-2 acquisition in this run. Sentinel-2 revisits every ~5 days; "
                  "re-run the pipeline with a later season end date to bring in newer images.")
    if not cfg.get("crop", {}).get("target_crop"):
        st.badge("Demo area, awaiting VGreen pilot", icon=":material/science:", color="orange")

if bundle is None:
    fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
    if fields is None:
        st.info("Run the pipeline's `boundaries` and `crop` stages to fill this page.", title="Nothing yet")
        st.stop()
    desc = cal = series = None
else:
    fields, series, desc, cal = bundle

sample_n = sum((rf["strata"] or {}).get("allocation", {}).values())
with st.grid(5, gap="small"):
    st.metric("Fields delineated", f"{len(fields):,}", border=True, height="stretch",
              help="Field polygons found by Module 1 inside the cropland mask.")
    st.metric("Cropland mapped", f"{fields['acres'].sum():,.0f} ac", border=True, height="stretch",
              help=f"{fields['kanal'].sum():,.0f} kanal · {fields['hectares'].sum():,.0f} ha. Geodesic area of "
                   "all delineated fields; not yet error-adjusted.")
    st.metric("Median field", f"{fields['acres'].median():.2f} ac", border=True, height="stretch",
              help=f"{fields['kanal'].median():.1f} kanal. Published Punjab average ≈ 1.2 acres.")
    st.metric("Crop groups", len(desc) if desc is not None else "–", border=True, height="stretch",
              help="Groups of fields with the same seasonal growth pattern (change k in the sidebar).")
    st.metric("Field-check points", sample_n or "–", border=True, height="stretch",
              help="Stratified random points for VGreen staff to verify (Module 3).")

left, right = st.columns([3, 2], gap="medium")
with left, st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Map", anchor=False)
        view = st.segmented_control("Map layer", ["Crop groups", "Peak greenness", "Satellite"],
                                    default="Crop groups", key="ov_view", label_visibility="collapsed")
    view = view or "Crop groups"
    sp = season_products(str(rd), mtime(rd / "s2_cube.npz")) if (rd / "s2_cube.npz").exists() else None
    tooltip = {"Field": "field_id", "Acres": "acres", "Kanal": "kanal"}
    if desc is not None:
        tooltip |= {"Group": "label", "Pattern": "pattern", "Peak": "NDVI_peak_date"}
    if view == "Crop groups" and desc is not None:
        colors = dict(zip(desc["label"], desc["color"]))
        field_map(rd, fields=fields, fill=fill_by_category(fields, "label", colors), tooltip=tooltip,
                  background=sp and sp["rgb_year"], height=520, key="ov_map",
                  alt="Fields coloured by crop group over the satellite image")
        legend([(f"{r.label} · {r.pattern}", r.color) for r in desc.itertuples()])
    elif view == "Peak greenness" and sp:
        field_map(rd, fields=fields, background=sp["peak_ndvi"], tooltip=tooltip, height=520, key="ov_map_ndvi",
                  outline=(40, 40, 40, 140), alt="Peak NDVI of the season with field outlines")
        ramp_legend(GREENS, 0.05, 0.9, "Peak NDVI (90th percentile of the season)")
    else:
        field_map(rd, fields=fields, background=sp and sp["rgb_year"], tooltip=tooltip, height=520,
                  key="ov_map_rgb", alt="Sentinel-2 true-colour composite with field outlines")
        st.caption("Sentinel-2 true-colour composite of the season's clear dates; white lines = delineated fields.")

with right, st.container(border=True, height="stretch"):
    st.subheader("Where the acres are", anchor=False)
    if desc is None:
        st.caption("Crop groups appear after the `crop` stage.")
    else:
        d = desc.assign(pct=(desc["share"] * 100).round(0).astype(int).astype(str) + " %",
                        ac=desc["acres"].round(0))
        y = alt.Y("label:N", title=None, sort=desc["label"].tolist(), axis=alt.Axis(labelFontWeight="bold"))
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=22).encode(
            x=alt.X("acres:Q", title="Mapped acres (unadjusted)", axis=alt.Axis(gridOpacity=0.4)), y=y,
            color=alt.Color("label:N", scale=alt.Scale(domain=d["label"].tolist(), range=d["color"].tolist()),
                            legend=None),
            tooltip=[alt.Tooltip("label:N", title="Group"), alt.Tooltip("pattern:N", title="Pattern"),
                     alt.Tooltip("fields:Q", title="Fields", format=","),
                     alt.Tooltip("acres:Q", title="Acres", format=",.0f"), alt.Tooltip("pct:N", title="Share")])
        text = bars.mark_text(align="left", dx=6, fontSize=12).encode(
            text=alt.Text("ac:Q", format=",.0f"), color=alt.value("#475569"))
        st.altair_chart((bars + text).properties(height=50 + 44 * len(d)),
                        alt="Mapped acres per crop group")
        for r in desc.itertuples():
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.html(f"<span style='display:inline-block;width:14px;height:14px;border-radius:4px;"
                            f"background:{r.color}'></span>", width="content")
                    st.markdown(f"**{r.label}** · {r.pattern}")
                st.caption(f"{r.fields:,} fields · {r.acres:,.0f} acres ({r.share:.0%}) · "
                           f"peak in {r.peak_month} (NDVI {r.peak_ndvi:.2f}) · median field {r.median_acres:.2f} ac")

if desc is not None:
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True, height="stretch"):
        st.subheader("Growth through the season", anchor=False)
        st.caption("Mean NDVI of each group's fields (band = ±1 SD). Rabi crops peak Feb–Mar and are "
                   "harvested Apr–May; kharif crops peak Aug–Oct.")
        st.altair_chart(profile_chart(fields, series, desc, height=280), alt="Mean NDVI per crop group over the season")
    with c2, st.container(border=True, height="stretch"):
        st.subheader("Crop calendar", anchor=False)
        st.caption("Green-up → harvest window of each group (half-maximum of its NDVI curve); ◆ = peak.")
        st.altair_chart(calendar_chart(cal, desc), alt="Growing windows of each crop group")

st.caption("Acres here are map counts. Final acreage with a 95 % confidence interval comes from the field-check "
           "sample on the *3 · Acreage & supply* page.")
