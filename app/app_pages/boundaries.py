import tempfile
from pathlib import Path

import altair as alt
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st

from common import crop_bundle, load_geo, load_table, mtime, require_run
from viz import BLUES, GREENS, field_map, fill_by_value, ramp_legend, season_products, selected_field

from cropacre.boundary.area import compare_with_reference
from cropacre.boundary.evaluate import evaluate_boundaries

rd = require_run()
fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
if fields is None:
    st.warning("Run the pipeline's `boundaries` stage first.", title="No boundaries yet")
    st.stop()
bundle = crop_bundle(rd)
if bundle is not None:
    extra = bundle[0][["field_id", "label", "pattern", "NDVI_peak_date"]]
    fields = fields.merge(extra, on="field_id", how="left")
fields["marla"] = fields["acres"] * 160


@st.cache_data(show_spinner=False)
def centroids(path: str, mt: float) -> pd.DataFrame:
    g = gpd.read_file(path)
    c = g.geometry.representative_point().to_crs(4326)
    return pd.DataFrame({"field_id": g.field_id, "lon": c.x.round(6), "lat": c.y.round(6)})


st.title("Module 1 · Field boundaries", anchor=False)
st.caption("Edges from the whole season's Sentinel-2 images → watershed segmentation at 5 m → merging of "
           "neighbours with the same growth curve. Every field's area is measured on the ellipsoid (geodesic) "
           "and cross-checked two other ways.")

with st.grid(5, gap="small"):
    st.metric("Fields", f"{len(fields):,}", border=True, height="stretch")
    st.metric("Total area", f"{fields.acres.sum():,.0f} ac", border=True, height="stretch",
              help=f"{fields.kanal.sum():,.0f} kanal · {fields.hectares.sum():,.0f} ha")
    st.metric("Median field", f"{fields.acres.median():.2f} ac", border=True, height="stretch",
              help=f"{fields.kanal.median():.1f} kanal")
    st.metric("90 % of fields under", f"{fields.acres.quantile(0.9):.1f} ac", border=True, height="stretch")
    st.metric("Flagged for review", int(fields.large_segment.sum()), border=True, height="stretch",
              help="Segments larger than the configured maximum field size: possible merged fields.")

sp = season_products(str(rd), mtime(rd / "s2_cube.npz")) if (rd / "s2_cube.npz").exists() else None
left, right = st.columns([3, 1.25], gap="medium")
with left, st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Delineated fields", anchor=False)
        view = st.segmented_control("Colour by", ["Outlines", "Field size", "Boundary confidence"],
                                    default="Outlines", key="b_view", label_visibility="collapsed")
    view = view or "Outlines"
    tip = {"Field": "field_id", "Acres": "acres", "Kanal": "kanal", "Boundary confidence": "boundary_strength"}
    map_key = f"b_map_{view}"
    picked = selected_field(st.session_state.get(map_key))
    if picked is not None and picked != st.session_state.get("b_last_pick"):
        st.session_state.b_last_pick = picked
        st.session_state.b_field_box = picked
    if view == "Field size":
        vmax = float(fields.acres.quantile(0.95))
        fill = fill_by_value(fields, "acres", 0, vmax, BLUES)
        legend_fn = lambda: ramp_legend(BLUES, 0, vmax, "Field size (acres)")  # noqa: E731
    elif view == "Boundary confidence":
        lo, hi = fields.boundary_strength.quantile([0.05, 0.95])
        fill = fill_by_value(fields, "boundary_strength", float(lo), float(hi), GREENS)
        legend_fn = lambda: ramp_legend(GREENS, float(lo), float(hi), "Mean edge strength on the field border",  # noqa: E731
                                        fmt="{:.2f}")
    else:
        fill, legend_fn = None, lambda: st.caption(  # noqa: E731
            "White lines = field boundaries over the season's true-colour composite. Hover a field for its number.")
    ev = field_map(rd, fields=fields, fill=fill, background=sp and sp["rgb_year"], tooltip=tip,
                   highlight=st.session_state.get("b_field_box"), height=560, key=map_key, selectable=True,
                   alt="Delineated field boundaries over the satellite image")
    legend_fn()

with right, st.container(border=True, height="stretch"):
    fid = st.selectbox("Field #", sorted(fields.field_id.astype(int).tolist()), index=None, key="b_field_box",
                       placeholder="Type or pick a field number", help="Hover the map to see a field's number.")
    if fid is None:
        st.subheader("Field details", anchor=False)
        st.caption(":material/touch_app: Hover a field on the map to see its number and area, then enter it above "
                   "for acres, kanal, marla, the area check and a Google Maps link.")
        big = fields.nlargest(1, "acres").iloc[0]
        st.caption(f"Largest field: #{int(big.field_id)} ({big.acres:.1f} ac). Smallest kept field: "
                   f"{fields.acres.min() * 160:.0f} marla.")
    else:
        f = fields[fields.field_id == fid].iloc[0]
        st.subheader(f"Field #{fid}", anchor=False)
        if isinstance(f.get("label"), str):
            st.badge(f"{f['label']} · {f['pattern']}", icon=":material/eco:", color="green")
        st.metric("Area", f"{f.acres:.2f} acres", border=True)
        st.table(pd.DataFrame({"Unit": ["Kanal", "Marla", "Hectares", "m² (geodesic)"],
                               "Value": [f"{f.kanal:.1f}", f"{f.marla:.0f}", f"{f.hectares:.3f}",
                                         f"{f.area_m2_geodesic:,.0f}"]}), hide_index=True,
                 alt=f"Area of field {fid} in local units")
        st.caption(f"Area check: UTM {f.utm_vs_geodesic_pct:+.3f} % · 10 m pixel count "
                   f"{f.raster_vs_geodesic_pct:+.1f} % vs geodesic")
        if bundle is not None:
            s = bundle[1]
            s = s[(s.field_id == fid) & (s["index"].isin(["NDVI", "CIre"]))]
            if len(s):
                ch = alt.Chart(s).mark_line(strokeWidth=2).encode(
                    x=alt.X("date:T", title=None, axis=alt.Axis(format="%b", tickCount="month")),
                    y=alt.Y("value:Q", title=None), color=alt.Color("index:N", title=None,
                                                                   legend=alt.Legend(orient="top")),
                    tooltip=[alt.Tooltip("index:N"), alt.Tooltip("date:T", format="%d %b"),
                             alt.Tooltip("value:Q", format=".2f")])
                st.altair_chart(ch.properties(height=150), alt=f"NDVI and chlorophyll index of field {fid}")
        c = centroids(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
        ll = c[c.field_id == fid].iloc[0]
        st.link_button("Open in Google Maps", f"https://maps.google.com/?q={ll.lat},{ll.lon}",
                       icon=":material/map:", width="stretch")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Field size distribution", anchor=False)
    h = alt.Chart(fields).mark_bar(color="#257de0", cornerRadiusEnd=3).encode(
        x=alt.X("acres:Q", bin=alt.Bin(step=0.25, extent=[0, 8]), title="Field size (acres, bins of 2 kanal)"),
        y=alt.Y("count():Q", title="Fields", axis=alt.Axis(gridOpacity=0.4)),
        tooltip=[alt.Tooltip("acres:Q", bin=alt.Bin(step=0.25, extent=[0, 8]), title="Acres"),
                 alt.Tooltip("count():Q", title="Fields")])
    med = alt.Chart(pd.DataFrame({"m": [fields.acres.median()]})).mark_rule(color="#f47230", strokeWidth=2,
                                                                         strokeDash=[4, 3]).encode(x="m:Q")
    st.altair_chart((h + med).properties(height=260), alt="Histogram of field sizes in acres")
    st.caption(f"Dashed line = median {fields.acres.median():.2f} acres. Fields above 8 acres "
               f"({(fields.acres > 8).sum()}) are not shown.")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Are the acres right? Three-way area check", anchor=False)
    cc = pd.read_csv(rd / "area_crosscheck.csv")
    st.dataframe(cc, hide_index=True, alt="Total area by measurement method", column_config={
        "method": "Method", "total_m2": st.column_config.NumberColumn("Total m²", format="%,.0f"),
        "total_acres": st.column_config.NumberColumn("Acres", format="%,.1f"),
        "diff_vs_geodesic_pct": st.column_config.NumberColumn("vs geodesic", format="%+.3f %%"),
        "note": "Note"})
    err = fields[["acres", "raster_vs_geodesic_pct"]].assign(abs_err=lambda d: d.raster_vs_geodesic_pct.abs())
    sc = alt.Chart(err).mark_circle(size=14, opacity=0.35, color="#257de0").encode(
        x=alt.X("acres:Q", scale=alt.Scale(type="log"), title="Field size (acres, log)"),
        y=alt.Y("abs_err:Q", title="|10 m pixel count − polygon| %", axis=alt.Axis(gridOpacity=0.4)),
        tooltip=[alt.Tooltip("acres:Q", format=".2f"), alt.Tooltip("abs_err:Q", format=".1f", title="Error %")])
    st.altair_chart(sc.properties(height=170), alt="Per-field raster area error against field size")
    st.caption(f"UTM differs from geodesic by {fields.utm_vs_geodesic_pct.abs().mean():.3f} % per field, exactly "
               f"the map-projection scale factor ({fields.utm_k2_expected_pct.mean():.3f} %). The 10 m pixel count "
               f"differs by {fields.raster_vs_geodesic_pct.abs().mean():.1f} % on average, shrinking as fields "
               "get larger: pixels along the border are only partly inside the field.")

ftw_p = rd / "ftw.npz"
if ftw_p.exists():
    with st.expander("Why not just use a global AI field model? (Fields of The World check)",
                     icon=":material/science:"):
        ftw = np.load(ftw_p)
        st.markdown(
            f"The Fields-of-The-World 2025 global field map gives this area a field probability of at most "
            f"**{float(ftw['field'].max()):.2f}**: **{(ftw['field'] > 0.5).mean():.2%}** of pixels pass its 0.5 "
            "threshold, so it finds almost no fields here. Pakistan is not in its training data. Its *boundary* "
            "channel still follows real field edges, so the pipeline uses it only as a down-weighted edge cue.")

with st.container(border=True):
    st.subheader("Accuracy against surveyed plots", anchor=False)
    st.caption("Upload field outlines digitised on drone imagery or walked with GPS by VGreen (GeoJSON or "
               "GeoPackage). Metrics follow the Fields-of-The-World benchmark.")
    up = st.file_uploader("Reference field polygons", type=["geojson", "json", "gpkg"])
    if up is not None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / up.name
            p.write_bytes(up.getvalue())
            ref = gpd.read_file(p)
        if ref.crs is None:
            ref = ref.set_crs(4326)
        geo = load_geo(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
        m = evaluate_boundaries(geo, ref)
        with st.grid(5, gap="small"):
            st.metric("Reference fields", m["n_reference"], border=True)
            st.metric("Pixel IoU", f"{m['pixel_iou']:.2f}", border=True)
            st.metric("Object mIoU", f"{m['object_miou']:.2f}", border=True)
            st.metric("Detected (IoU ≥ 0.5)", f"{m['detection_rate']:.0%}", border=True)
            st.metric("Mean split", f"{m['mean_split']:.2f}", border=True)
        st.dataframe(compare_with_reference(geo, ref), hide_index=True, alt="Area error per reference plot")

with st.expander("All fields (table and download)", icon=":material/table:"):
    cols = ["field_id", "acres", "kanal", "marla", "hectares", "area_m2_geodesic", "area_m2_utm",
            "area_m2_raster", "boundary_strength", "large_segment"]
    st.dataframe(fields[cols], hide_index=True, alt="Per-field areas", column_config={
        "acres": st.column_config.NumberColumn(format="%.2f"), "kanal": st.column_config.NumberColumn(format="%.1f"),
        "marla": st.column_config.NumberColumn(format="%.0f"), "hectares": st.column_config.NumberColumn(format="%.3f"),
        "boundary_strength": st.column_config.ProgressColumn("Boundary confidence", min_value=0.0,
                                                             max_value=float(fields.boundary_strength.max()))})
    geo = load_geo(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
    with st.container(horizontal=True):
        st.download_button("Fields (GeoJSON)", geo.to_crs(4326).to_json(), "fields.geojson",
                           mime="application/geo+json", icon=":material/download:")
        st.download_button("Field areas (CSV)", fields[cols].to_csv(index=False), "field_areas.csv",
                           mime="text/csv", icon=":material/download:")
