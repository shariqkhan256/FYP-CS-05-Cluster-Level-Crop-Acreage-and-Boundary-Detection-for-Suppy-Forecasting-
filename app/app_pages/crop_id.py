import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, require_run, run_files, mtime
from viz import (GROUP_COLORS, calendar_chart, field_map, fill_by_category, group_scale, legend, profile_chart,
                 season_products, selected_field)

import croptype_view
from cropacre.indices import index_table

rd = require_run()
rf = run_files(rd)
bundle = crop_bundle(rd)
if bundle is None:
    st.warning("Run the pipeline's `crop` stage first.", title="No crop features yet")
    st.stop()
fields, series, desc, cal = bundle
res = rf["crop"] or {}
sup = res.get("supervised")

st.title("Module 2 · Crop identification", anchor=False)
st.caption("Which crop is in every field, season by season. A model trained on 85,618 ground-surveyed fields across "
           "Pakistan (Asian Development Bank crop-type survey) reads each field's monthly Sentinel-2 signature: "
           "greenness, leaf chlorophyll (red-edge) and moisture.")

tab_types, tab_groups = st.tabs([":material/grass: Crop types", ":material/scatter_plot: Growth-pattern groups"])
with tab_types:
    croptype_view.render(rd)

with tab_groups:
    if sup:
        with st.grid(4, gap="small"):
            st.metric("Labelled fields", sup["n_labelled"], border=True)
            st.metric("Accuracy (spatial CV)", f"{sup['overall_accuracy']:.1%}", border=True)
            st.metric("Macro F1", f"{sup['macro_f1']:.2f}", border=True)
            st.metric("Kappa", f"{sup['kappa']:.2f}", border=True)
    else:
        st.caption("Fields grouped purely by the shape of their year-long growth curves (k-means, no labels). Useful "
                   "to see cropping patterns - single vs double cropping, early vs late sowing - independently of the "
                   "crop-type model.")

    # ----------------------------------------------------------------- group cards
    ndvi = series[series["index"] == "NDVI"].merge(fields[["field_id", "cluster"]], on="field_id")
    spark = ndvi[ndvi.cluster >= 0].groupby(["cluster", "date"])["value"].mean()
    with st.grid(min(len(desc), 4), gap="small"):
        for r in desc.itertuples():
            st.metric(f"{r.label} · {r.pattern}", f"{r.acres:,.0f} ac", border=True, height="stretch",
                      chart_data=spark.loc[r.group].round(3).tolist(), chart_type="area",
                      delta=f"{r.share:.0%} of cropland · peak {r.peak_month}", delta_color="off", delta_arrow="off",
                      help=f"{r.fields:,} fields · median field {r.median_acres:.2f} ac · peak NDVI {r.peak_ndvi:.2f}. "
                           "Sparkline = mean NDVI through the season.")

    # ----------------------------------------------------------------- map + field inspector
    sp = season_products(str(rd), mtime(rd / "s2_cube.npz")) if (rd / "s2_cube.npz").exists() else None
    colors = dict(zip(desc.label, desc.color))
    color_col = "label"
    if sup and "predicted_crop" in fields:
        if st.segmented_control("Colour fields by", ["Crop group", "Predicted crop"], default="Crop group",
                                key="c_colour") == "Predicted crop":
            color_col = "predicted_crop"
            crops = sorted(fields.predicted_crop.dropna().unique())
            colors = {c: GROUP_COLORS[i % len(GROUP_COLORS)] for i, c in enumerate(crops)}

    left, right = st.columns([3, 1.35], gap="medium")
    map_key = f"c_map_{color_col}_{len(desc)}"
    # A map click fills the field box (Streamlit's pydeck selection stops reporting clicks once a map holds
    # more than ~1,000 objects, so the searchable box is the dependable way to pick a field).
    picked = selected_field(st.session_state.get(map_key))
    if picked is not None and picked != st.session_state.get("c_last_pick"):
        st.session_state.c_last_pick = picked
        st.session_state.c_field_box = picked
    with left, st.container(border=True):
        st.subheader("Crop map", anchor=False)
        field_map(rd, fields=fields, fill=fill_by_category(fields, color_col, colors),
                  background=sp and sp["rgb_year"], height=540, key=map_key, selectable=True,
                  highlight=st.session_state.get("c_field_box"),
                  tooltip={"Field": "field_id", "Group": "label", "Pattern": "pattern", "Acres": "acres",
                           "Green-up": "NDVI_sos_date", "Peak": "NDVI_peak_date"},
                  alt="Fields coloured by crop group")
        patt = desc.set_index("label")["pattern"]
        legend([(f"{k} · {patt[k]}" if k in patt else k, v) for k, v in colors.items()])

    with right, st.container(border=True, height="stretch"):
        fid = st.selectbox("Field #", sorted(fields.field_id.astype(int).tolist()), index=None, key="c_field_box",
                           placeholder="Type or pick a field number", help="Hover the map to see a field's number.")
        if fid is None:
            st.subheader("Field inspector", anchor=False)
            st.caption(":material/touch_app: Hover a field on the map to see its number and growth dates, then enter it "
                       "above to compare its greenness and chlorophyll curves with its group's average.")
        else:
            f = fields[fields.field_id == fid].iloc[0]
            st.subheader(f"Field #{fid}", anchor=False)
            st.badge(f"{f['label']} · {f['pattern']}", icon=":material/eco:", color="green")
            n_seasons = int(f.NDVI_n_seasons) if pd.notna(f.NDVI_n_seasons) else "–"
            st.caption(f"{f.acres:.2f} acres ({f.kanal:.1f} kanal) · green-up {f.get('NDVI_sos_date', '–')} · "
                       f"peak {f.get('NDVI_peak_date', '–')} · {n_seasons} season(s)")
            rows = []
            members = set(fields.field_id[fields.cluster == f.cluster])
            for ix in ("NDVI", "CIre", "NDRE", "MTCI"):
                s = series[series["index"] == ix]
                own = s[s.field_id == fid][["date", "value"]].assign(curve="This field")
                grp = s[s.field_id.isin(members)].groupby("date")["value"].mean().reset_index()
                rows += [own.assign(index=ix), grp.assign(curve="Group average", index=ix)]
            d = pd.concat(rows)
            ch = alt.Chart(d).mark_line(strokeWidth=2).encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b", tickCount=4)),
                y=alt.Y("value:Q", title=None),
                color=alt.Color("curve:N", title=None, sort=["This field", "Group average"],
                                scale=alt.Scale(range=["#14201A", colors.get(f[color_col], "#999")]),
                                legend=alt.Legend(orient="top")),
                strokeDash=alt.StrokeDash("curve:N", legend=None, sort=["This field", "Group average"],
                                          scale=alt.Scale(range=[[1, 0], [4, 3]])),
                tooltip=[alt.Tooltip("curve:N"), alt.Tooltip("date:T", format="%d %b"),
                         alt.Tooltip("value:Q", format=".2f")]
            ).properties(height=88).facet(
                row=alt.Row("index:N", title=None, sort=["NDVI", "CIre", "NDRE", "MTCI"],
                            header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold"))
            ).resolve_scale(y="independent")
            st.altair_chart(ch, alt=f"NDVI, CIre, NDRE and MTCI curves of field {fid} against its group average")

    # ----------------------------------------------------------------- signatures + chlorophyll
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Growth signatures", anchor=False)
            idx_opts = [i for i in ("NDVI", "CIre", "NDRE", "MTCI", "S2REP", "NDMI") if i in set(series["index"])]
            idx = st.segmented_control("Index", idx_opts, default="NDVI", key="c_idx", label_visibility="collapsed")
        idx = idx or "NDVI"
        st.altair_chart(profile_chart(fields, series, desc, index=idx, height=290),
                        alt=f"Mean {idx} of each crop group through the season")
        st.caption({"NDVI": "Greenness: canopy amount. Saturates near 0.9 at full cover.",
                    "CIre": "Red-edge chlorophyll index: leaf chlorophyll content, keeps rising after NDVI saturates.",
                    "NDRE": "Normalised difference red-edge: chlorophyll/nitrogen status.",
                    "MTCI": "MERIS terrestrial chlorophyll index: canopy chlorophyll.",
                    "S2REP": "Red-edge position (nm): shifts to longer wavelengths as chlorophyll increases.",
                    "NDMI": "Moisture index: crop water content (irrigation, stress)."}.get(idx, ""))

    with c2, st.container(border=True, height="stretch"):
        st.subheader("Why chlorophyll? Separating dense crops", anchor=False)
        pts = fields[(fields.cluster >= 0)][["field_id", "label", "NDVI_max", "CIre_max", "acres"]].dropna()
        pts = pts.sample(min(len(pts), 2000), random_state=0)
        sc = alt.Chart(pts).mark_circle(size=22, opacity=0.55, stroke="white", strokeWidth=0.4).encode(
            x=alt.X("NDVI_max:Q", title="Peak NDVI (greenness)", scale=alt.Scale(zero=False)),
            y=alt.Y("CIre_max:Q", title="Peak CIre (leaf chlorophyll)", axis=alt.Axis(gridOpacity=0.4)),
            color=alt.Color("label:N", scale=group_scale(desc), title=None, legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("field_id:Q", title="Field"), alt.Tooltip("label:N", title="Group"),
                     alt.Tooltip("NDVI_max:Q", format=".2f"), alt.Tooltip("CIre_max:Q", format=".2f"),
                     alt.Tooltip("acres:Q", format=".2f")])
        st.altair_chart(sc.properties(height=290), alt="Peak NDVI against peak red-edge chlorophyll index per field")
        st.caption("Above NDVI ≈ 0.8 the greenness axis flattens while chlorophyll still spreads fields apart. That "
                   "extra contrast is why the red-edge bands are in the feature set. With labels, the ablation test "
                   "measures the gain (literature: +1.6 to +3 % accuracy).")

    with st.container(border=True):
        st.subheader("Crop calendar", anchor=False)
        st.caption("Green-up → harvest window of each group from its mean NDVI curve (half-maximum crossings); ◆ = peak. "
                   "VGreen can use this to plan field checks while the crop is still standing.")
        st.altair_chart(calendar_chart(cal, desc), alt="Growing windows of each crop group")

    # ----------------------------------------------------------------- supervised results
    if sup:
        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(border=True, height="stretch"):
            st.subheader("Does chlorophyll help? Feature ablation", anchor=False)
            if (rd / "feature_ablation.csv").exists():
                st.dataframe(pd.read_csv(rd / "feature_ablation.csv"), hide_index=True,
                             alt="Accuracy by feature set (spatial cross-validation)")
        with c2, st.container(border=True, height="stretch"):
            st.subheader("Importance by feature group", anchor=False)
            gi = pd.DataFrame(sup["group_importance"])
            st.bar_chart(gi, x="group", y="importance", horizontal=True, sort="-importance",
                         alt="Permutation importance per feature group")
        with st.container(border=True):
            st.subheader("Per-class accuracy", anchor=False)
            st.dataframe(pd.DataFrame(sup["per_class"]), hide_index=True, alt="Precision, recall and F1 per class")
            st.dataframe(pd.DataFrame(sup["confusion"]), alt="Confusion matrix (rows = reference, columns = predicted)")

    with st.expander("Spectral indices used (with sources)", icon=":material/menu_book:"):
        st.dataframe(pd.DataFrame(index_table(), columns=["index", "description", "group", "reference"]),
                     hide_index=True, alt="Spectral indices and literature references")
        sil = res.get("clustering", {}).get("silhouette", {})
        if sil:
            st.caption(f"Pipeline default k = {res['clustering']['k']} (silhouette by k: "
                       + ", ".join(f"{k}: {v:.2f}" for k, v in sil.items()) + "). Change k in the sidebar.")
