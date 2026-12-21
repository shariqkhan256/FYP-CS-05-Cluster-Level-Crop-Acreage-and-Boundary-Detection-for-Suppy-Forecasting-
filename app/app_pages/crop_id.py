import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, k_control, mtime, require_run, run_files
from viz import (TOKENS, calendar_chart, field_map, fill_by_category, group_scale, legend, note, profile_chart,
                 ranked_bars, season_image, selected_field)

import croptype_view
from cropacre.indices import index_table

rd = require_run()
rf = run_files(rd)

# A segmented control, not st.tabs: hidden tabs would still build their maps on every rerun.
view = st.segmented_control("Show", ["Crop types", "Growth patterns"], default="Crop types", key="cid_view",
                            label_visibility="collapsed") or "Crop types"

if view == "Crop types":
    croptype_view.render(rd)
    st.stop()

# ============================================================================ growth patterns (no labels)
bundle = crop_bundle(rd)
if bundle is None:
    st.title("No growth patterns yet", anchor=False)
    st.warning("Run the pipeline's `crop` stage first.", title="No crop features yet", icon=":material/hourglass_empty:")
    st.stop()
fields, series, desc, cal = bundle
res = rf["crop"] or {}

st.title(f"Fields follow {len(desc)} growth patterns", anchor=False)
note("Fields grouped only by the shape of their year-long greenness curve, without any crop labels. Useful to "
     "see single against double cropping and early against late sowing, independently of the crop-type model.")
with st.container(horizontal=True, vertical_alignment="bottom"):
    k_control(rd)

colors = dict(zip(desc.label, desc.color))
map_key = f"c_map_{len(desc)}"
# A map click fills the field box (pydeck selection stops reporting clicks past ~1,000 objects, so the box is the
# dependable way to pick a field).
picked = selected_field(st.session_state.get(map_key))
if picked is not None and picked != st.session_state.get("c_last_pick"):
    st.session_state.c_last_pick = picked
    st.session_state.c_field_box = picked

with st.container(border=True):
    st.subheader("Growth-pattern map", anchor=False)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        field_map(rd, fields=fields, fill=fill_by_category(fields, "label", colors),
                  background=season_image(str(rd), mtime(rd / "rgb.png")), height=500, key=map_key, selectable=True,
                  highlight=st.session_state.get("c_field_box"),
                  tooltip={"Field": "field_id", "Group": "label", "Pattern": "pattern", "Acres": "acres",
                           "Green from": "NDVI_sos_date", "Greenest": "NDVI_peak_date"},
                  alt="Fields coloured by growth-pattern group")
        legend([(f"{r.label}: {r.pattern}", r.color) for r in desc.itertuples()])
    with right:
        fid = st.selectbox("Field number", sorted(fields.field_id.astype(int).tolist()), index=None, key="c_field_box",
                           placeholder="Pick a field, or click one on the map",
                           help="Hover the map to see a field's number.")
        if fid is None:
            st.markdown("**Acres by group**")
            ranked_bars(desc[["label", "acres", "fields"]].rename(columns={"label": "group"}), "group", "acres", colors,
                        order=desc.label.tolist(),
                        tooltip=[alt.Tooltip("group:N", title="Group"),
                                 alt.Tooltip("acres:Q", format=",.0f", title="Acres"),
                                 alt.Tooltip("fields:Q", format=",", title="Fields")],
                        alt_text="Acres per growth-pattern group")
            for r in desc.itertuples():
                note(f"**{r.label}**: {r.pattern}. Greenest in {r.peak_month}; {r.fields:,} fields, median "
                     f"{r.median_acres:.2f} acres.")
        else:
            f = fields[fields.field_id == fid].iloc[0]
            st.subheader(f"Field {fid}", anchor=False)
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{f['label']}: {f['pattern']}", icon=":material/eco:", color="green")
            st.markdown(f"{f.acres:.2f} acres ({f.kanal:.1f} kanal). Green from {f.get('NDVI_sos_date', '–')}, "
                        f"greenest {f.get('NDVI_peak_date', '–')}.")
            rows = []
            members = set(fields.field_id[fields.cluster == f.cluster])
            for ix in ("NDVI", "CIre"):
                s = series[series["index"] == ix]
                own = s[s.field_id == fid][["date", "value"]].assign(curve="This field")
                grp = s[s.field_id.isin(members)].groupby("date")["value"].mean().reset_index()
                rows += [own.assign(index=ix), grp.assign(curve="Group average", index=ix)]
            d = pd.concat(rows)
            d["index"] = d["index"].map({"NDVI": "Greenness (NDVI)", "CIre": "Leaf chlorophyll (CIre)"})
            ch = alt.Chart(d).mark_line(strokeWidth=2).encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b", tickCount=4, labelColor=TOKENS["muted"])),
                y=alt.Y("value:Q", title=None, axis=alt.Axis(labelColor=TOKENS["muted"], gridColor=TOKENS["grid"])),
                color=alt.Color("curve:N", title=None, sort=["This field", "Group average"],
                                scale=alt.Scale(range=[TOKENS["ink"], colors.get(f["label"], "#999")]),
                                legend=alt.Legend(orient="top", labelColor=TOKENS["ink"])),
                strokeDash=alt.StrokeDash("curve:N", legend=None, sort=["This field", "Group average"],
                                          scale=alt.Scale(range=[[1, 0], [4, 3]])),
                tooltip=[alt.Tooltip("curve:N", title="Curve"), alt.Tooltip("date:T", format="%d %b", title="Date"),
                         alt.Tooltip("value:Q", format=".2f", title="Value")]
            ).properties(height=100).facet(
                row=alt.Row("index:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left",
                                                                    labelFontWeight="bold", labelColor=TOKENS["ink"]))
            ).resolve_scale(y="independent")
            st.altair_chart(ch, alt=f"Greenness and chlorophyll of field {fid} against its group average")
            note("The closer the solid line follows the dashed one, the more typical the field is for its group.")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Greenness through the year", anchor=False)
    st.altair_chart(profile_chart(fields, series, desc, height=280), alt="Mean greenness of each group over the year")
    note("Average greenness (NDVI) of each group's fields; the band covers most fields (±1 SD). Winter (rabi) crops "
         "peak in February–March, summer (kharif) crops in August–October.")
with c2, st.container(border=True, height="stretch"):
    st.subheader("When each group is green", anchor=False)
    st.altair_chart(calendar_chart(cal, desc), alt="Green windows of each group")
    note("Green-up to harvest window of each group (half its peak greenness); the diamond marks the peak.")

with st.expander("Why chlorophyll? Evidence for the FYP report", icon=":material/science:"):
    pts = fields[(fields.cluster >= 0)][["field_id", "label", "NDVI_max", "CIre_max", "acres"]].dropna()
    pts = pts.sample(min(len(pts), 2000), random_state=0)
    sc = alt.Chart(pts).mark_circle(size=22, opacity=0.55, stroke="white", strokeWidth=0.4).encode(
        x=alt.X("NDVI_max:Q", title="Peak greenness (NDVI)", scale=alt.Scale(zero=False)),
        y=alt.Y("CIre_max:Q", title="Peak leaf chlorophyll (CIre)", axis=alt.Axis(gridColor=TOKENS["grid"])),
        color=alt.Color("label:N", scale=group_scale(desc), title=None, legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("field_id:Q", title="Field"), alt.Tooltip("label:N", title="Group"),
                 alt.Tooltip("NDVI_max:Q", format=".2f", title="Peak NDVI"),
                 alt.Tooltip("CIre_max:Q", format=".2f", title="Peak CIre"), alt.Tooltip("acres:Q", format=".2f")])
    st.altair_chart(sc.properties(height=300), alt="Peak NDVI against peak red-edge chlorophyll index per field")
    note("Above NDVI ≈ 0.8 greenness stops rising while chlorophyll still spreads fields apart, which is why the "
         "red-edge bands are in the feature set.")
    st.dataframe(pd.DataFrame(index_table(), columns=["index", "description", "group", "reference"]),
                 hide_index=True, alt="Spectral indices and literature references")
    sil = res.get("clustering", {}).get("silhouette", {})
    if sil:
        note(f"Statistical default: {res['clustering']['k']} groups (silhouette by k: "
             + ", ".join(f"{k}: {v:.2f}" for k, v in sil.items()) + ").")

sup = res.get("supervised")
if sup:
    with st.expander("Classifier trained on VGreen's labelled fields", icon=":material/fact_check:"):
        with st.grid(4, gap="small"):
            st.metric("Labelled fields", sup["n_labelled"], border=True)
            st.metric("Accuracy (spatial cross-validation)", f"{sup['overall_accuracy']:.1%}", border=True)
            st.metric("Macro-F1", f"{sup['macro_f1']:.2f}", border=True)
            st.metric("Kappa", f"{sup['kappa']:.2f}", border=True)
        st.dataframe(pd.DataFrame(sup["per_class"]), hide_index=True, alt="Precision, recall and F1 per class")
        st.dataframe(pd.DataFrame(sup["confusion"]), alt="Confusion matrix (rows = reference, columns = predicted)")
        if (rd / "feature_ablation.csv").exists():
            st.dataframe(pd.read_csv(rd / "feature_ablation.csv"), hide_index=True,
                         alt="Accuracy by feature set (spatial cross-validation)")
