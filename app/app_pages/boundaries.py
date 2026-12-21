import tempfile
from pathlib import Path

import altair as alt
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st

from common import crop_bundle, load_geo, load_table, mtime, require_run
from viz import (BLUES, GREENS, TOKENS, answer, field_map, fill_by_value, note, ramp_legend, season_image,
                 selected_field)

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


med = fields.acres.median()
flagged = int(fields.large_segment.sum())
answer(f"{len(fields):,} fields found; half are smaller than {med:.1f} acres",
       [("straighten", f"{fields.acres.sum():,.0f} acres in all ({fields.kanal.sum():,.0f} kanal)"),
        ("bar_chart", f"9 in 10 fields are under {fields.acres.quantile(0.9):.1f} acres"),
        ("flag", f"{flagged} unusually large field{'s' if flagged != 1 else ''} to check")])

with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Field boundaries", anchor=False)
        view = st.segmented_control("Colour by", ["Outlines", "Field size", "Edge sharpness"],
                                    default="Outlines", key="b_view", label_visibility="collapsed") or "Outlines"
    map_key = f"b_map_{view}"
    picked = selected_field(st.session_state.get(map_key))
    if picked is not None and picked != st.session_state.get("b_last_pick"):
        st.session_state.b_last_pick = picked
        st.session_state.b_field_box = picked
    left, right = st.columns([3, 2], gap="medium")
    with left:
        tip = {"Field": "field_id", "Acres": "acres", "Kanal": "kanal"}
        if view == "Field size":
            vmax = float(fields.acres.quantile(0.95))
            fill = fill_by_value(fields, "acres", 0, vmax, BLUES)
            legend_fn = lambda: ramp_legend(BLUES, 0, vmax, "Field size", fmt="{:.0f} ac")  # noqa: E731
        elif view == "Edge sharpness":
            lo, hi = fields.boundary_strength.quantile([0.05, 0.95])
            fill = fill_by_value(fields, "boundary_strength", float(lo), float(hi), GREENS)
            legend_fn = lambda: ramp_legend(GREENS, float(lo), float(hi), "How sharp the field's edge is",  # noqa: E731
                                            low="faint", high="sharp")
        else:
            fill, legend_fn = None, lambda: note(  # noqa: E731
                "White lines are the field boundaries over the season's satellite image. Hover a field for its "
                "number and area.")
        field_map(rd, fields=fields, fill=fill, background=season_image(str(rd), mtime(rd / "rgb.png")), tooltip=tip,
                  highlight=st.session_state.get("b_field_box"), height=500, key=map_key, selectable=True,
                  alt="Field boundaries over the satellite image")
        legend_fn()
    with right:
        fid = st.selectbox("Field number", sorted(fields.field_id.astype(int).tolist()), index=None, key="b_field_box",
                           placeholder="Pick a field, or click one on the map",
                           help="Hover the map to see a field's number.")
        if fid is None:
            st.markdown("**How big the fields are**")
            h = alt.Chart(fields).mark_bar(color=BLUES[4], cornerRadiusEnd=3).encode(
                x=alt.X("acres:Q", bin=alt.Bin(step=0.25, extent=[0, 6]), title="Field size (acres)",
                        axis=alt.Axis(labelColor=TOKENS["muted"], titleColor=TOKENS["muted"])),
                y=alt.Y("count():Q", title="Fields", axis=alt.Axis(labelColor=TOKENS["muted"], titleColor=TOKENS["muted"],
                                                                    gridColor=TOKENS["grid"], tickCount=4)),
                tooltip=[alt.Tooltip("acres:Q", bin=alt.Bin(step=0.25, extent=[0, 6]), title="Acres"),
                         alt.Tooltip("count():Q", title="Fields")])
            rule = alt.Chart(pd.DataFrame({"m": [med]})).mark_rule(color=TOKENS["ink"], strokeWidth=1.5,
                                                                   strokeDash=[4, 3]).encode(x="m:Q")
            st.altair_chart((h + rule).properties(height=230).configure_view(stroke=None),
                            alt="Histogram of field sizes in acres")
            big = fields.nlargest(1, "acres").iloc[0]
            note(f"Dashed line: the middle field, {med:.2f} acres ({fields.kanal.median():.1f} kanal). "
                 f"{(fields.acres > 6).sum()} fields above 6 acres are not shown; the largest is field "
                 f"{int(big.field_id)} at {big.acres:.1f} acres.")
        else:
            f = fields[fields.field_id == fid].iloc[0]
            st.subheader(f"Field {fid}", anchor=False)
            if isinstance(f.get("label"), str):
                st.badge(f"{f['label']}: {f['pattern']}", icon=":material/eco:", color="green")
            st.metric("Area", f"{f.acres:.2f} acres", border=True)
            st.table(pd.DataFrame({"Unit": ["Kanal", "Marla", "Hectares", "Square metres"],
                                   "Value": [f"{f.kanal:.1f}", f"{f.marla:.0f}", f"{f.hectares:.3f}",
                                             f"{f.area_m2_geodesic:,.0f}"]}), hide_index=True,
                     alt=f"Area of field {fid} in local units")
            note(f"Measured on the curved Earth. A flat-map measurement differs by {f.utm_vs_geodesic_pct:+.3f} %, "
                 f"counting 10 m pixels by {f.raster_vs_geodesic_pct:+.1f} %.")
            c = centroids(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
            ll = c[c.field_id == fid].iloc[0]
            st.link_button("Open in Google Maps", f"https://maps.google.com/?q={ll.lat},{ll.lon}",
                           icon=":material/map:", width="stretch")

with st.container(border=True):
    st.subheader("Are the acres right?", anchor=False)
    cc = pd.read_csv(rd / "area_crosscheck.csv")
    utm = fields.utm_vs_geodesic_pct.abs().mean()
    st.markdown(f"Yes, to within **{utm:.2f} %**. Every field is measured on the curved Earth (geodesic) and checked "
                "two other ways; the flat-map result differs only by the map projection's known scale factor "
                f"({fields.utm_k2_expected_pct.mean():.3f} %).")
    cc["method"] = cc["method"].map({"geodesic": "Curved Earth (used)", "utm": "Flat map (UTM)",
                                     "raster": "Counting 10 m pixels"}).fillna(cc["method"])
    st.dataframe(cc, hide_index=True, width="stretch", alt="Total area by measurement method", column_config={
        "method": st.column_config.TextColumn("Method", width="medium"),
        "total_m2": st.column_config.NumberColumn("Square metres", format="%,.0f"),
        "total_acres": st.column_config.NumberColumn("Acres", format="%,.1f"),
        "diff_vs_geodesic_pct": st.column_config.NumberColumn("Difference", format="%+.3f %%"),
        "note": st.column_config.TextColumn("Note", width="large")})
    with st.expander("Per-field pixel-count error (evidence)", icon=":material/scatter_plot:"):
        err = fields[["acres", "raster_vs_geodesic_pct"]].assign(abs_err=lambda d: d.raster_vs_geodesic_pct.abs())
        sc = alt.Chart(err).mark_circle(size=14, opacity=0.35, color=BLUES[4]).encode(
            x=alt.X("acres:Q", scale=alt.Scale(type="log"), title="Field size (acres, log scale)"),
            y=alt.Y("abs_err:Q", title="Pixel-count error (%)", axis=alt.Axis(gridColor=TOKENS["grid"])),
            tooltip=[alt.Tooltip("acres:Q", format=".2f", title="Acres"),
                     alt.Tooltip("abs_err:Q", format=".1f", title="Error %")])
        st.altair_chart(sc.properties(height=220), alt="Per-field pixel-count area error against field size")
        note(f"Counting 10 m pixels is off by {fields.raster_vs_geodesic_pct.abs().mean():.1f} % on average, less "
             "for larger fields: pixels along the border are only partly inside the field. That is why acres come "
             "from the polygon, not from pixels.")

ftw_p = rd / "ftw.npz"
if ftw_p.exists():
    with st.expander("Why not use a global AI field map? (Fields of The World check)", icon=":material/science:"):
        ftw = np.load(ftw_p)
        st.markdown(
            f"The Fields-of-The-World 2025 global field map gives this area a field probability of at most "
            f"**{float(ftw['field'].max()):.2f}**: **{(ftw['field'] > 0.5).mean():.2%}** of pixels pass its 0.5 "
            "threshold, so it finds almost no fields here. Pakistan is not in its training data. Its *boundary* "
            "channel still follows real field edges, so the pipeline uses it only as a down-weighted edge cue.")

with st.container(border=True):
    st.subheader("Check against surveyed plots", anchor=False)
    note("Upload field outlines that VGreen traced on drone images or walked with GPS (GeoJSON or GeoPackage). "
         "Scores follow the Fields of The World benchmark.")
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

with st.expander("All fields: table and downloads", icon=":material/table:"):
    cols = ["field_id", "acres", "kanal", "marla", "hectares", "area_m2_geodesic", "area_m2_utm",
            "area_m2_raster", "boundary_strength", "large_segment"]
    st.dataframe(fields[cols], hide_index=True, alt="Per-field areas", column_config={
        "acres": st.column_config.NumberColumn(format="%.2f"), "kanal": st.column_config.NumberColumn(format="%.1f"),
        "marla": st.column_config.NumberColumn(format="%.0f"), "hectares": st.column_config.NumberColumn(format="%.3f"),
        "boundary_strength": st.column_config.ProgressColumn("Edge sharpness", min_value=0.0,
                                                             max_value=float(fields.boundary_strength.max()))})
    geo = load_geo(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
    with st.container(horizontal=True):
        st.download_button("Fields (GeoJSON)", geo.to_crs(4326).to_json(), "fields.geojson",
                           mime="application/geo+json", icon=":material/download:")
        st.download_button("Field areas (CSV)", fields[cols].to_csv(index=False), "field_areas.csv",
                           mime="text/csv", icon=":material/download:")
