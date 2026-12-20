"""Crop-type section of the Crop identification page (Module 2b)."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import load_json, load_parquet, load_table, mtime
from viz import (BLUES, CROP_COLORS, STATUS_COLORS, field_map, fill_by_category, fill_by_value, legend, ramp_legend,
                 season_products, selected_field)

STATUS_LABEL = {"unfamiliar": "Unfamiliar crop", "not_cropped": "Not cropped", "no_data": "Too cloudy"}
STATUS_HELP = {
    "ok": "Matches a surveyed crop.",
    "unfamiliar": "Its growth curve is further from every surveyed field of the predicted crop than 99 % of "
                  "held-out survey fields are. Likely a crop the survey does not cover (gram, fodder, vegetables, "
                  "orchard) - check it in the field.",
    "not_cropped": "Peak greenness this season is below that of 99 % of surveyed crop fields: fallow, bare or "
                   "built-up.",
    "no_data": "Fewer than 4 of the 7 months had a cloud-free view.",
}


def month_names(months: list[str]) -> list[str]:
    return [pd.Timestamp(m.replace("_", "-") + "-01").strftime("%b") for m in months]


def load(rd: Path):
    summ = load_json(str(rd / "croptype.json"), mtime(rd / "croptype.json"))
    if not summ or not summ.get("seasons"):
        return None
    preds = {s["key"]: load_parquet(str(rd / f"croptype_{s['key']}.parquet"), mtime(rd / f"croptype_{s['key']}.parquet"))
             for s in summ["seasons"]}
    return summ, preds


def display_class(row) -> str:
    return row["crop"] if row["status"] == "ok" else STATUS_LABEL.get(row["status"], row["status"])


def render(rd: Path):
    loaded = load(rd)
    if loaded is None:
        st.info("Run the pipeline's `croptype` stage to identify crops: "
                "`python -m cropacre.pipeline --config <config> --stages croptype sample`.",
                title="No crop-type results yet", icon=":material/info:")
        return
    summ, preds = loaded
    seasons = {s["name"]: s for s in summ["seasons"]}
    names = list(seasons)
    with st.container(horizontal=True, vertical_alignment="center"):
        name = st.segmented_control("Season", names, default=names[-1], key="ct_season",
                                    label_visibility="collapsed") or names[-1]
        S = seasons[name]
        st.badge(f"{S['start']} → {S['end']}", icon=":material/calendar_month:", color="gray")
        local = S["model"].get("local") or {}
        if local:
            st.badge(f"{local['overall_accuracy']:.0%} accurate on {local['n']} surveyed {local['district']} fields",
                     icon=":material/verified:", color="green",
                     help="Model trained WITHOUT this district's survey fields, then tested on them.")

    key = S["key"]
    P = preds[key].copy()
    fields = load_table(str(rd / "fields_crop.gpkg"), mtime(rd / "fields_crop.gpkg"))
    P = P.merge(fields[["field_id", "acres", "kanal"]], on="field_id", how="left")
    P["class"] = P.apply(display_class, axis=1)
    mnames = month_names(S["months"])
    colors = {**CROP_COLORS, **STATUS_COLORS}

    # ------------------------------------------------------------ headline: acres per crop
    by = P.groupby("class").agg(acres=("acres", "sum"), fields=("field_id", "size")).sort_values("acres", ascending=False)
    crops = [c for c in by.index if c in CROP_COLORS]
    others = [c for c in by.index if c not in CROP_COLORS]
    total = by.acres.sum()
    prof = S["model"].get("profiles", {})
    with st.grid(min(len(crops) + (1 if others else 0), 5), gap="small"):
        for c in crops:
            st.metric(c, f"{by.acres[c]:,.0f} ac", border=True, height="stretch",
                      chart_data=prof.get(c), chart_type="area",
                      delta=f"{by.acres[c] / total:.0%} of area · {by.fields[c]:,} fields", delta_color="off",
                      delta_arrow="off",
                      help="Mapped (unadjusted) acres. Sparkline = median NDVI of this crop's surveyed fields, "
                           f"{mnames[0]}–{mnames[-1]}.")
        if others:
            st.metric("Unrecognised / not cropped", f"{by.acres[others].sum():,.0f} ac", border=True,
                      height="stretch",
                      delta=" · ".join(f"{o}: {by.fields[o]:,}" for o in others), delta_color="off", delta_arrow="off",
                      help="Fields the model does not label with a surveyed crop: " +
                           " ".join(f"**{STATUS_LABEL.get(k, k)}** - {v}" for k, v in STATUS_HELP.items() if k != "ok"))

    # ------------------------------------------------------------ map + inspector
    sp = season_products(str(rd), mtime(rd / "s2_cube.npz")) if (rd / "s2_cube.npz").exists() else None
    left, right = st.columns([3, 1.35], gap="medium")
    with left, st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Crop map", anchor=False)
            view = st.segmented_control("Colour", ["Crop", "Confidence"], default="Crop", key="ct_view",
                                        label_visibility="collapsed") or "Crop"
        map_key = f"ct_map_{key}_{view}"
        picked = selected_field(st.session_state.get(map_key))
        if picked is not None and picked != st.session_state.get("ct_last_pick"):
            st.session_state.ct_last_pick = picked
            st.session_state.ct_field_box = picked
        tip = P.assign(conf=(P.confidence * 100).round(0).astype("Int64").astype(str) + " %",
                       alts=P["set"].str.replace("|", ", "))
        if view == "Crop":
            fill = fill_by_category(tip, "class", colors, alpha=190)
        else:
            fill = fill_by_value(tip.fillna({"confidence": 0}), "confidence", 0.3, 1.0, BLUES)
        field_map(rd, fields=tip, fill=fill, background=sp and sp["rgb_year"], height=540, key=map_key,
                  selectable=True, highlight=st.session_state.get("ct_field_box"),
                  tooltip={"Field": "field_id", "Crop": "class", "Confidence": "conf", "Could also be": "alts",
                           "Acres": "acres"},
                  alt=f"Fields coloured by identified crop, {name}")
        if view == "Crop":
            legend([(c, colors[c]) for c in crops + others])
        else:
            ramp_legend(BLUES, 0.3, 1.0, "Model confidence", "{:.0%}")
        st.caption("Hover a field for its crop, confidence and the alternatives the model cannot rule out "
                   "(90 % prediction set).")

    with right, st.container(border=True, height="stretch"):
        fid = st.selectbox("Field #", sorted(P.field_id.astype(int).tolist()), index=None, key="ct_field_box",
                           placeholder="Type or pick a field number", help="Hover the map to see a field's number.")
        if fid is None:
            st.subheader("Field inspector", anchor=False)
            st.caption(":material/touch_app: Enter a field number to see how sure the model is, which crops it "
                       "weighed, and how the field's greenness compares with surveyed fields of that crop.")
        else:
            inspector(P[P.field_id == fid].iloc[0], S, mnames, colors)

    # ------------------------------------------------------------ acres + signature check
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True, height="stretch"):
        st.subheader("Acres by crop", anchor=False)
        d = by.reset_index().rename(columns={"class": "crop"})
        d["share"] = d.acres / total
        order = crops + others
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("acres:Q", title="Mapped acres (unadjusted)", axis=alt.Axis(gridOpacity=0.4)),
            y=alt.Y("crop:N", sort=order, title=None),
            color=alt.Color("crop:N", scale=alt.Scale(domain=order, range=[colors[c] for c in order]), legend=None),
            tooltip=[alt.Tooltip("crop:N"), alt.Tooltip("acres:Q", format=",.0f"), alt.Tooltip("fields:Q", format=","),
                     alt.Tooltip("share:Q", format=".1%")])
        text = bars.mark_text(align="left", dx=4, fontSize=11, color="#555").encode(
            text=alt.Text("acres:Q", format=",.0f"), color=alt.value("#555"))
        st.altair_chart((bars + text).properties(height=max(140, 32 * len(order))),
                        alt="Mapped acres per identified crop")
        st.caption("Map counts. The error-adjusted acreage with a 95 % confidence interval comes from the field "
                   "check on the *Acreage & supply* page, which now samples by these crops.")

    with c2, st.container(border=True, height="stretch"):
        st.subheader("Signature check", anchor=False)
        rows = []
        for c in crops:
            sub = P[P["class"] == c]
            for t, m in enumerate(mnames):
                rows.append(dict(crop=c, month=m, t=t, source="Our fields (mean)", ndvi=sub[f"NDVI_m{t}"].mean()))
                if c in prof:
                    rows.append(dict(crop=c, month=m, t=t, source="Surveyed fields (median)", ndvi=prof[c][t]))
        d = pd.DataFrame(rows)
        if len(d):
            ch = alt.Chart(d).mark_line(strokeWidth=2).encode(
                x=alt.X("month:N", sort=mnames, title=None,
                        axis=alt.Axis(labelAngle=0, labelExpr="substring(datum.label, 0, 1)")),
                y=alt.Y("ndvi:Q", title=None, scale=alt.Scale(domain=[0, 0.9]), axis=alt.Axis(tickCount=3)),
                color=alt.Color("crop:N", scale=alt.Scale(domain=crops, range=[colors[c] for c in crops]),
                                legend=None),
                strokeDash=alt.StrokeDash("source:N", title=None,
                                          sort=["Our fields (mean)", "Surveyed fields (median)"],
                                          scale=alt.Scale(range=[[1, 0], [4, 3]]),
                                          legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=2,
                                                            symbolStrokeColor="#475569")),
                tooltip=["crop:N", "source:N", "month:N", alt.Tooltip("ndvi:Q", format=".2f")]
            ).properties(width=105, height=80).facet(
                facet=alt.Facet("crop:N", sort=crops, title=None,
                                header=alt.Header(labelFontWeight="bold", labelFontSize=12)),
                columns=4, spacing=10)
            st.altair_chart(ch, alt="Monthly NDVI of our fields per identified crop against the surveyed median")
        st.caption("NDVI by month. Solid = our fields identified as the crop; dashed = the survey's fields of that "
                   "crop (2022-23). Matching shapes mean the identification is plausible. A shift of a few weeks is "
                   "normal between years.")

    accuracy_section(S, colors)


def inspector(f: pd.Series, S: dict, mnames: list[str], colors: dict):
    st.subheader(f"Field #{int(f.field_id)}", anchor=False)
    color = {"ok": "green", "unfamiliar": "orange", "not_cropped": "gray", "no_data": "gray"}.get(f.status, "gray")
    st.badge(f["class"], icon=":material/grass:", color=color)
    if pd.notna(f.get("confidence")):
        st.caption(f"{f.acres:.2f} acres ({f.kanal:.1f} kanal) · confidence {f.confidence:.0%} · "
                   f"could also be: {f['set'].replace('|', ', ')}")
    st.caption(STATUS_HELP.get(f.status, ""))
    pcols = [c for c in f.index if c.startswith("p_")]
    if pcols:
        d = pd.DataFrame({"crop": [c[2:] for c in pcols], "p": [float(f[c]) for c in pcols]}).sort_values(
            "p", ascending=False)
        ch = alt.Chart(d).mark_bar(cornerRadiusEnd=3, height=12).encode(
            x=alt.X("p:Q", title="Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("crop:N", sort=d.crop.tolist(), title=None),
            color=alt.Color("crop:N", scale=alt.Scale(domain=list(d.crop), range=[colors.get(c, "#999")
                                                                                   for c in d.crop]), legend=None),
            tooltip=["crop:N", alt.Tooltip("p:Q", format=".1%")])
        st.altair_chart(ch.properties(height=28 * len(d) + 30), alt="Crop probabilities for this field")
    prof = S["model"].get("profiles", {})
    rows = [dict(month=m, t=t, curve="This field", ndvi=float(f[f"NDVI_m{t}"])) for t, m in enumerate(mnames)]
    top = f.crop if isinstance(f.crop, str) else None
    if top in prof:
        rows += [dict(month=m, t=t, curve=f"Surveyed {top}", ndvi=prof[top][t]) for t, m in enumerate(mnames)]
    d = pd.DataFrame(rows)
    ch = alt.Chart(d).mark_line(strokeWidth=2, point=True).encode(
        x=alt.X("month:N", sort=mnames, title=None), y=alt.Y("ndvi:Q", title="NDVI", scale=alt.Scale(domain=[0, 0.9])),
        color=alt.Color("curve:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(range=["#14201A", colors.get(top, "#999")])),
        strokeDash=alt.StrokeDash("curve:N", legend=None, scale=alt.Scale(range=[[1, 0], [4, 3]])),
        tooltip=["curve:N", "month:N", alt.Tooltip("ndvi:Q", format=".2f")])
    st.altair_chart(ch.properties(height=170), alt="This field's monthly NDVI against the surveyed median")


def accuracy_section(S: dict, colors: dict):
    M = S["model"]
    cv, local, conf = M["district_cv"], M.get("local") or {}, M["conformal"]
    with st.container(border=True):
        st.subheader("How accurate is it?", anchor=False)
        st.caption(f"Trained on {M['n_train']:,} fields from the Asian Development Bank crop-type survey "
                   f"({M['districts']} districts, {S['name'].split()[0]} 2022-23 season). Every score below is "
                   "measured on districts the model never saw while training.")
        with st.grid(5, gap="small"):
            st.metric("Accuracy · unseen districts", f"{cv['overall_accuracy']:.1%}", border=True,
                      help="5-fold cross-validation with whole districts held out (no district in both train and "
                           "test).")
            st.metric("Macro-F1 · unseen districts", f"{cv['macro_f1']:.2f}", border=True,
                      help="Average F1 over crops, so minor crops count as much as wheat or rice.")
            if local:
                st.metric(f"Accuracy · {local['district']}", f"{local['overall_accuracy']:.1%}", border=True,
                          help=f"Trained without {local['district']}, tested on its {local['n']} surveyed fields - "
                               "the best estimate of accuracy in this AOI.")
                st.metric(f"Macro-F1 · {local['district']}", f"{local['macro_f1']:.2f}", border=True)
            rr = conf["region_robust"]
            st.metric("Prediction-set coverage", f"{rr['coverage']:.1%}", border=True,
                      help=f"Target 90 %. The 'could also be' list contains the true crop this often (mean "
                           f"{rr['mean_set_size']:.2f} crops per list). Region-robust calibration: worst district "
                           f"{rr['worst_district_coverage']:.0%}.")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            src = local if local else cv
            pc = pd.DataFrame(src["per_class"])
            st.markdown(f"**Per crop** · {'held-out ' + local['district'] if local else 'unseen districts'}")
            st.dataframe(pc, hide_index=True, width="stretch", column_config={
                "crop": "Crop",
                "precision": st.column_config.ProgressColumn("Precision", format="percent", min_value=0, max_value=1,
                                                             help="Of fields mapped as this crop, share that are."),
                "recall": st.column_config.ProgressColumn("Recall", format="percent", min_value=0, max_value=1,
                                                          help="Of this crop's fields, share the map finds."),
                "f1": st.column_config.NumberColumn("F1", format="%.2f"),
                "support": st.column_config.NumberColumn("Surveyed fields")}, alt="Precision, recall and F1 per crop")
        with c2:
            cm = src["confusion"]
            labs = cm["labels"]
            m = np.array(cm["matrix"], float)
            rowp = m / np.maximum(m.sum(1, keepdims=True), 1)
            d = pd.DataFrame([dict(truth=a, predicted=b, n=int(m[i, j]), share=rowp[i, j])
                              for i, a in enumerate(labs) for j, b in enumerate(labs)])
            st.markdown("**Confusion** · rows = surveyed crop, columns = mapped crop")
            base = alt.Chart(d).encode(x=alt.X("predicted:N", sort=labs, title=None, axis=alt.Axis(labelAngle=-30)),
                                       y=alt.Y("truth:N", sort=labs, title=None))
            heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
                color=alt.Color("share:Q", scale=alt.Scale(range=BLUES[:1] + BLUES[3:], domain=[0, 1]), legend=None),
                tooltip=["truth:N", "predicted:N", alt.Tooltip("n:Q", title="fields"),
                         alt.Tooltip("share:Q", format=".0%", title="share of row")])
            txt = base.mark_text(fontSize=11).encode(
                text=alt.Text("n:Q"), color=alt.condition("datum.share > 0.5", alt.value("white"), alt.value("#333")))
            st.altair_chart((heat + txt).properties(height=34 * len(labs) + 40),
                            alt="Confusion matrix of surveyed against mapped crops")

    bench = M.get("benchmark")
    if bench:
        with st.container(border=True):
            st.subheader("Compared with published deep-learning models", anchor=False)
            d = pd.DataFrame(bench)
            d["who"] = np.where(d.source == "this project", "This project", "Ali et al. 2026")
            ch = alt.Chart(d).mark_circle(size=140, opacity=1, stroke="white", strokeWidth=1.5).encode(
                x=alt.X("macro_f1:Q", title="Macro-F1 on the paper's held-out districts (higher is better)",
                        scale=alt.Scale(zero=False, nice=False,
                                        domain=[d.macro_f1.min() - 0.01, min(1, d.macro_f1.max() + 0.01)])),
                y=alt.Y("model:N", sort=alt.EncodingSortField("macro_f1", order="descending"), title=None,
                        axis=alt.Axis(labelLimit=320, labelFontSize=12, labelOverlap=False)),
                color=alt.Color("who:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=["This project", "Ali et al. 2026"],
                                                range=["#008a17", "#b9bec4"])),
                tooltip=["model:N", "who:N", alt.Tooltip("macro_f1:Q", format=".3f"),
                         alt.Tooltip("overall_accuracy:Q", format=".1%", title="accuracy")])
            d["x0"] = d.macro_f1.min() - 0.01
            rule = alt.Chart(d).mark_rule(strokeWidth=1, color="#d0d4d9").encode(
                x="x0:Q", x2="macro_f1:Q", y=alt.Y("model:N", sort=alt.EncodingSortField("macro_f1", order="descending")))
            lab = alt.Chart(d).mark_text(align="left", dx=10, fontSize=11, color="#475569").encode(
                x="macro_f1:Q", y=alt.Y("model:N", sort=alt.EncodingSortField("macro_f1", order="descending")),
                text=alt.Text("macro_f1:Q", format=".3f"))
            st.altair_chart((rule + ch + lab).properties(height=30 * len(d) + 30),
                            alt="Macro-F1 of this project's model against published models on the same test fields")
            st.caption("Same test fields (whole districts held out, split published with the dataset). The paper's "
                       "models are deep networks trained on a GPU; ours is gradient-boosted trees on engineered "
                       "chlorophyll and phenology features, trained on a laptop CPU in minutes.")

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True, height="stretch"):
        st.subheader("Does chlorophyll help?", anchor=False)
        abl = M.get("ablation")
        if abl:
            d = pd.DataFrame(abl)
            lab = {"broadband": "Visible + NIR + SWIR only", "rededge": "+ red-edge bands",
                   "chlorophyll": "+ chlorophyll indices"}
            d["features"] = d.feature_set.map(lab)
            long = d.melt(id_vars=["features"], value_vars=[c for c in ("cv_macro_f1", "local_macro_f1") if c in d],
                          var_name="test", value_name="macro_f1")
            long["test"] = long.test.map({"cv_macro_f1": "Unseen test districts",
                                          "local_macro_f1": f"{(M.get('local') or {}).get('district', 'Local')}"})
            ch = alt.Chart(long).mark_bar(cornerRadiusEnd=3, height=14).encode(
                x=alt.X("macro_f1:Q", title="Macro-F1", scale=alt.Scale(zero=False)),
                y=alt.Y("features:N", sort=list(lab.values()), title=None, axis=alt.Axis(labelLimit=220)),
                yOffset="test:N",
                color=alt.Color("test:N", title=None, scale=alt.Scale(range=["#9dc8f7", "#1b64be"]),
                                legend=alt.Legend(orient="top")),
                tooltip=["features:N", "test:N", alt.Tooltip("macro_f1:Q", format=".3f")])
            st.altair_chart(ch.properties(height=200), alt="Macro-F1 with and without red-edge / chlorophyll features")
            b = d.set_index("feature_set")
            gain = b.cv_macro_f1["chlorophyll"] - b.cv_macro_f1["broadband"]
            msg = f"Adding red-edge + chlorophyll changes macro-F1 by **{gain:+.3f}** in unseen districts"
            if "local_oa" in b:
                msg += (f" and accuracy in {(M.get('local') or {}).get('district', 'the local district')} by "
                        f"**{(b.local_oa['chlorophyll'] - b.local_oa['broadband']) * 100:+.1f} points**")
            st.caption(msg + ". Same model and test fields, three feature sets. Red-edge bands sit on the chlorophyll "
                       "absorption edge; CIre, NDRE, MTCI and GCVI turn them into leaf-chlorophyll estimates. They help "
                       "most where crops are equally green but differ in leaf chemistry (Kharif).")
        else:
            st.caption("Run `python scripts/croptype_evaluate.py` to measure it.")
    with c2, st.container(border=True, height="stretch"):
        st.subheader("What the model looks at", anchor=False)
        imp = pd.Series(M["importance_by_variable"]).rename("share").reset_index().rename(columns={"index": "variable"})
        fam = {"B5": "Red-edge", "B6": "Red-edge", "B7": "Red-edge", "B8A": "Red-edge", "CIre": "Chlorophyll index",
               "NDRE": "Chlorophyll index", "MTCI": "Chlorophyll index", "GCVI": "Chlorophyll index"}
        imp["family"] = imp.variable.map(fam).fillna("Visible / NIR / SWIR")
        imp = imp.head(14)
        ch = alt.Chart(imp).mark_bar(cornerRadiusEnd=3, height=12).encode(
            x=alt.X("share:Q", title="Share of model gain", axis=alt.Axis(format="%")),
            y=alt.Y("variable:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("family:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Visible / NIR / SWIR", "Red-edge", "Chlorophyll index"],
                                            range=["#9aa0a6", "#257de0", "#008a17"])),
            tooltip=["variable:N", "family:N", alt.Tooltip("share:Q", format=".1%")])
        st.altair_chart(ch.properties(height=22 * len(imp) + 20), alt="Feature importance by variable")
