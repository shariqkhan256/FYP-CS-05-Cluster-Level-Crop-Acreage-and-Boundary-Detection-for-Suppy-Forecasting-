"""Crop-type section of the Crop identification page (Module 2b)."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import load_json, load_parquet, load_table, mtime
from viz import (BLUES, CROP_COLORS, OTHER_COLOR, OTHER_LABEL, STATUS_COLORS, TOKENS, field_map, fill_by_category,
                 fill_by_value, legend, note, answer, ramp_legend, ranked_bars, season_image, selected_field)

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


def with_class(pred: pd.DataFrame, fields: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined to field areas, with the class shown on maps (crop, or the status label)."""
    P = pred.merge(fields[["field_id", "acres", "kanal"]], on="field_id", how="left")
    P["class"] = P.apply(display_class, axis=1)
    return P


def acres_by_class(P: pd.DataFrame) -> pd.DataFrame:
    """Acres and field counts per class: crops by acres (largest first), then the status classes."""
    by = P.groupby("class").agg(acres=("acres", "sum"), fields=("field_id", "size"))
    crops = by[by.index.isin(list(CROP_COLORS))].sort_values("acres", ascending=False)
    rest = by[~by.index.isin(list(CROP_COLORS))].sort_values("acres", ascending=False)
    return pd.concat([crops, rest])


def _month_start(m: str) -> pd.Timestamp:
    return pd.Timestamp(m.replace("_", "-") + "-01")


@st.cache_data(show_spinner=False)
def _calendar(summ: dict, preds: dict, fields: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for S in summ["seasons"]:
        P = with_class(preds[S["key"]], fields)
        months = [_month_start(m) for m in S["months"]]
        cols = [f"NDVI_m{t}" for t in range(len(months))]
        for c, g in P[P.status == "ok"].groupby("crop"):
            v = g[cols].mean().to_numpy()
            if not np.isfinite(v).any():
                continue
            pk = int(np.nanargmax(v))
            thr = np.nanmin(v) + 0.5 * (np.nanmax(v) - np.nanmin(v))
            a = pk
            while a > 0 and v[a - 1] >= thr:
                a -= 1
            b = pk
            while b < len(v) - 1 and v[b + 1] >= thr:
                b += 1
            rows.append(dict(crop=c, season=S["name"], s_start=pd.Timestamp(S["start"]),
                             s_end=pd.Timestamp(S["end"]), start=months[a], end=months[b] + pd.offsets.MonthEnd(1),
                             peak=months[pk] + pd.Timedelta(days=14), peak_ndvi=float(v[pk]),
                             acres=float(g.acres.sum())))
    return pd.DataFrame(rows)


def crop_calendar(summ: dict, preds: dict, fields: pd.DataFrame) -> pd.DataFrame:
    """Green window of each crop per season, from the monthly mean NDVI of the fields mapped as that crop
    (months above half-way between the season's lowest and highest value). Real field data only."""
    return _calendar(summ, {k: v for k, v in preds.items()}, fields[["field_id", "acres", "kanal"]])


def calendar_chart(cal: pd.DataFrame) -> alt.LayerChart:
    order = (cal.sort_values(["start", "acres"], ascending=[True, False]).drop_duplicates("crop").crop.tolist())
    y = alt.Y("crop:N", sort=order, title=None,
              axis=alt.Axis(labelOverlap=False, labelColor=TOKENS["ink"], labelFontSize=13, ticks=False,
                            domain=False, labelPadding=8, labelLimit=200))
    x = alt.X("start:T", title=None, axis=alt.Axis(format="%b", tickCount="month", labelColor=TOKENS["muted"],
                                                     gridColor=TOKENS["grid"], domain=False))
    tip = [alt.Tooltip("crop:N", title="Crop"), alt.Tooltip("season:N", title="Season"),
           alt.Tooltip("start:T", format="%b %Y", title="Green from"),
           alt.Tooltip("end:T", format="%b %Y", title="Green until"),
           alt.Tooltip("peak:T", format="%b %Y", title="Greenest"),
           alt.Tooltip("acres:Q", format=",.0f", title="Acres")]
    seasons = cal.groupby("season").agg(a=("s_start", "min"), b=("s_end", "max")).reset_index()
    band = alt.Chart(seasons).mark_rect(color=TOKENS["surface-alt"], opacity=0.7).encode(x="a:T", x2="b:T")
    band_lab = alt.Chart(seasons).mark_text(align="left", baseline="top", dx=6, dy=-14, fontSize=12,
                                            color=TOKENS["muted"]).encode(x="a:T", y=alt.value(0), text="season:N")
    bars = alt.Chart(cal).mark_bar(height=14, cornerRadius=4).encode(
        x=x, x2="end:T", y=y, tooltip=tip,
        color=alt.Color("crop:N", scale=alt.Scale(domain=order, range=[CROP_COLORS.get(c, "#999") for c in order]),
                        legend=None))
    peak = alt.Chart(cal).mark_point(filled=True, size=60, color="white", stroke=TOKENS["ink"], strokeWidth=1.5
                                     ).encode(x="peak:T", y=y, tooltip=tip)
    return alt.layer(band, band_lab, bars, peak).properties(height=30 * len(order) + 24,
                                                            padding={"top": 18}).configure_view(stroke=None)


def render(rd: Path):
    """Crop types: answer, map with field panel, signature check, accuracy, and the model evidence."""
    loaded = load(rd)
    if loaded is None:
        st.title("Crop types not identified yet", anchor=False)
        st.info("Run the pipeline's crop-type step: "
                "`python -m cropacre.pipeline --config <config> --stages croptype sample`.",
                title="No crop-type results for this season", icon=":material/info:")
        return
    summ, preds = loaded
    seasons = {S["name"]: S for S in summ["seasons"]}
    names = list(seasons)
    S = seasons[st.session_state.get("ct_season") or names[-1]]
    fields = load_table(str(rd / "fields_crop.gpkg"), mtime(rd / "fields_crop.gpkg"))
    P = with_class(preds[S["key"]], fields)
    by = acres_by_class(P)
    crops = [c for c in by.index if c in CROP_COLORS]
    others = [c for c in by.index if c not in CROP_COLORS]
    total = by.acres.sum()
    mnames = month_names(S["months"])
    colors = {**CROP_COLORS, **STATUS_COLORS}
    local = S["model"].get("local") or {}

    # ------------------------------------------------------------ answer
    top3 = crops[:3]
    share = by.acres[top3].sum() / total
    head = (", ".join(c.lower() for c in top3[:-1]) + f" and {top3[-1].lower()}") if len(top3) > 1 else top3[0]
    facts = [("eco", f"{len(crops)} crops found in {len(P):,} fields")]
    if local:
        facts.append(("verified", f"{local['overall_accuracy']:.0%} right on {local['n']:,} surveyed {local['district']} fields"))
    facts.append(("database", f"Learned from {S['model']['n_train']:,} ground-surveyed fields across Pakistan"))
    answer(f"{head[0].upper() + head[1:]} cover {share:.0%} of {S['name']}", facts)

    # ------------------------------------------------------------ map + field panel
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Crop map", anchor=False)
            st.segmented_control("Season", names, default=names[-1], key="ct_season", label_visibility="collapsed")
            view = st.segmented_control("Colour", ["Crop", "How sure"], default="Crop", key="ct_view",
                                        label_visibility="collapsed") or "Crop"
        map_key = f"ct_map_{S['key']}_{view}"
        picked = selected_field(st.session_state.get(map_key))
        if picked is not None and picked != st.session_state.get("ct_last_pick"):
            st.session_state.ct_last_pick = picked
            st.session_state.ct_field_box = picked
        left, right = st.columns([3, 2], gap="medium")
        with left:
            tip = P.assign(conf=(P.confidence * 100).round(0).astype("Int64").astype(str) + " %",
                           alts=P["set"].str.replace("|", ", "))
            if view == "Crop":
                fill = fill_by_category(tip, "class", colors, alpha=200)
            else:
                fill = fill_by_value(tip.fillna({"confidence": 0}), "confidence", 0.3, 1.0, BLUES)
            field_map(rd, fields=tip, fill=fill, background=season_image(str(rd), mtime(rd / "rgb.png")), height=500,
                      key=map_key, selectable=True, highlight=st.session_state.get("ct_field_box"),
                      tooltip={"Field": "field_id", "Crop": "class", "How sure": "conf", "Could also be": "alts",
                               "Acres": "acres"},
                      alt=f"Fields coloured by identified crop, {S['name']}")
            if view == "Crop":
                legend([(c, colors[c]) for c in crops + others])
            else:
                ramp_legend(BLUES, 0.3, 1.0, "How sure the model is", "{:.0%}")
        with right:
            fid = st.selectbox("Field number", sorted(P.field_id.astype(int).tolist()), index=None,
                               key="ct_field_box", placeholder="Pick a field, or click one on the map",
                               help="Hover the map to see a field's number.")
            if fid is None:
                d = by.reset_index().rename(columns={"class": "crop"})
                d["crop"] = d.crop.where(d.crop.isin(crops), OTHER_LABEL)
                d = d.groupby("crop", as_index=False).agg(acres=("acres", "sum"), fields=("fields", "sum"))
                d["share"] = d.acres / d.acres.sum()
                st.markdown(f"**Acres by crop**")
                ranked_bars(d, "crop", "acres", {**CROP_COLORS, OTHER_LABEL: OTHER_COLOR},
                            order=crops + ([OTHER_LABEL] if others else []),
                            tooltip=[alt.Tooltip("crop:N", title="Crop"),
                                     alt.Tooltip("acres:Q", format=",.0f", title="Acres"),
                                     alt.Tooltip("fields:Q", format=",", title="Fields"),
                                     alt.Tooltip("share:Q", format=".0%", title="Share")],
                            alt_text=f"Acres per crop, {S['name']}")
                note("Map counts. Pick a field to see how sure the model is and what else it could be.")
            else:
                inspector(P[P.field_id == fid].iloc[0], S, mnames, colors)

    # ------------------------------------------------------------ signature check
    with st.container(border=True):
        st.subheader("Do these fields grow like the surveyed ones?", anchor=False)
        prof = S["model"].get("profiles", {})
        rows = []
        for c in crops:
            sub = P[P["class"] == c]
            for t, m in enumerate(mnames):
                rows.append(dict(crop=c, month=m, source="Fields here", ndvi=sub[f"NDVI_m{t}"].mean()))
                if c in prof:
                    rows.append(dict(crop=c, month=m, source="Surveyed fields", ndvi=prof[c][t]))
        d = pd.DataFrame(rows)
        if len(d):
            ch = alt.Chart(d).mark_line(strokeWidth=2).encode(
                x=alt.X("month:N", sort=mnames, title=None,
                        axis=alt.Axis(labelAngle=0, labelExpr="substring(datum.label, 0, 1)",
                                      labelColor=TOKENS["muted"])),
                y=alt.Y("ndvi:Q", title=None, scale=alt.Scale(domain=[0, 0.9]),
                        axis=alt.Axis(tickCount=3, labelColor=TOKENS["muted"], gridColor=TOKENS["grid"])),
                color=alt.Color("crop:N", scale=alt.Scale(domain=crops, range=[colors[c] for c in crops]), legend=None),
                strokeDash=alt.StrokeDash("source:N", title=None, sort=["Fields here", "Surveyed fields"],
                                          scale=alt.Scale(range=[[1, 0], [4, 3]]),
                                          legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=2,
                                                            symbolStrokeColor=TOKENS["ink"],
                                                            labelColor=TOKENS["ink"])),
                tooltip=[alt.Tooltip("crop:N", title="Crop"), alt.Tooltip("source:N", title="Curve"),
                         alt.Tooltip("month:N", title="Month"), alt.Tooltip("ndvi:Q", format=".2f", title="Greenness")]
            ).properties(width=195, height=90).facet(
                facet=alt.Facet("crop:N", sort=crops, title=None,
                                header=alt.Header(labelFontWeight="bold", labelFontSize=13, labelColor=TOKENS["ink"])),
                columns=4, spacing=14)
            st.altair_chart(ch, alt="Monthly greenness of fields here per crop against surveyed fields of that crop")
        note(f"Monthly greenness (NDVI), {mnames[0]} to {mnames[-1]}. Solid: fields here mapped as the crop; dashed: "
             "surveyed fields of that crop (2022-23). Similar shapes mean the crop names are plausible; a shift of a "
             "few weeks between years is normal.")

    accuracy_section(S, colors)


def inspector(f: pd.Series, S: dict, mnames: list[str], colors: dict):
    st.subheader(f"Field {int(f.field_id)}", anchor=False)
    color = {"ok": "green", "unfamiliar": "orange", "not_cropped": "gray", "no_data": "gray"}.get(f.status, "gray")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(f["class"], icon=":material/grass:", color=color)
        st.markdown(f":small[:gray[{f.acres:.2f} acres ({f.kanal:.1f} kanal)]]", width="content")
    if f.status == "ok" and pd.notna(f.get("confidence")):
        alts = [c for c in str(f["set"]).split("|") if c and c != f.crop]
        st.markdown(f"**{f.confidence:.0%} sure.** " + (f"Could also be {', '.join(alts)}." if alts
                                                         else "No other crop is likely."))
    else:
        st.markdown(STATUS_HELP.get(f.status, ""))
    pcols = [c for c in f.index if c.startswith("p_")]
    if pcols:
        d = pd.DataFrame({"crop": [c[2:] for c in pcols], "p": [float(f[c]) for c in pcols]})
        d = d[d.p >= 0.01].sort_values("p", ascending=False)
        ranked_bars(d, "crop", "p", colors, fmt=".0%", height_per_bar=24, xmax=1.15,
                    tooltip=[alt.Tooltip("crop:N", title="Crop"), alt.Tooltip("p:Q", format=".1%", title="Chance")],
                    alt_text="Chance of each crop for this field")
    prof = S["model"].get("profiles", {})
    top = f.crop if isinstance(f.crop, str) else None
    rows = [dict(month=m, curve="This field", ndvi=float(f[f"NDVI_m{t}"])) for t, m in enumerate(mnames)]
    if top in prof:
        rows += [dict(month=m, curve=f"Surveyed {top}", ndvi=prof[top][t]) for t, m in enumerate(mnames)]
    d = pd.DataFrame(rows)
    ch = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36)).encode(
        x=alt.X("month:N", sort=mnames, title=None, axis=alt.Axis(labelAngle=0, labelColor=TOKENS["muted"])),
        y=alt.Y("ndvi:Q", title="Greenness", scale=alt.Scale(domain=[0, 0.9]),
                axis=alt.Axis(tickCount=4, labelColor=TOKENS["muted"], titleColor=TOKENS["muted"],
                              gridColor=TOKENS["grid"])),
        color=alt.Color("curve:N", title=None, legend=alt.Legend(orient="top", labelColor=TOKENS["ink"]),
                        scale=alt.Scale(range=[TOKENS["ink"], colors.get(top, "#999")])),
        strokeDash=alt.StrokeDash("curve:N", legend=None, scale=alt.Scale(range=[[1, 0], [4, 3]])),
        tooltip=[alt.Tooltip("curve:N", title="Curve"), alt.Tooltip("month:N", title="Month"),
                 alt.Tooltip("ndvi:Q", format=".2f", title="Greenness")])
    st.altair_chart(ch.properties(height=170), alt="This field's monthly greenness against surveyed fields of its crop")
    note("Greenness (NDVI) each month; the closer the two curves, the more typical this field is for the crop.")


def accuracy_section(S: dict, colors: dict):
    M = S["model"]
    cv, local, conf = M["district_cv"], M.get("local") or {}, M["conformal"]
    rr = conf["region_robust"]
    with st.container(border=True):
        st.subheader("How sure is it?", anchor=False)
        with st.grid(3, gap="small"):
            if local:
                st.metric(f"Right in {local['district']}", f"{local['overall_accuracy']:.0%}", border=True,
                          height="stretch",
                          help=f"Trained without {local['district']}, then tested on its {local['n']} surveyed fields: "
                               "the best estimate of accuracy in this area.")
            st.metric("Right in districts it never saw", f"{cv['overall_accuracy']:.0%}", border=True,
                      height="stretch",
                      help="Whole districts held out of training, five times over (district-grouped cross-validation).")
            st.metric("'Could also be' list holds the right crop", f"{rr['coverage']:.0%}", border=True,
                      height="stretch",
                      help=f"Target 90 %. On average the list names {rr['mean_set_size']:.2f} crops; the worst district "
                           f"reaches {rr['worst_district_coverage']:.0%} (region-robust conformal calibration).")
        src = local if local else cv
        pc = pd.DataFrame(src["per_class"])
        cm = src["confusion"]
        mapped = dict(zip(cm["labels"], np.array(cm["matrix"]).sum(0).tolist()))
        pc["mapped"] = pc.crop.map(mapped).fillna(0).astype(int)
        pc["precision"] = (pc.precision * 100).round(0)
        pc["recall"] = (pc.recall * 100).round(0)
        st.markdown(f"**Crop by crop, {'surveyed ' + local['district'] + ' fields' if local else 'unseen districts'}**")
        st.dataframe(pc[["crop", "precision", "recall", "mapped", "support"]], hide_index=True, width="stretch",
                     alt="How often each crop is right and found", column_config={
                         "crop": "Crop",
                         "precision": st.column_config.ProgressColumn(
                             "When the map says this crop, it is right", format="%d%%", min_value=0, max_value=100,
                             help="Precision: of the test fields mapped as this crop, the share that really are."),
                         "recall": st.column_config.ProgressColumn(
                             "Share of this crop's fields the map finds", format="%d%%", min_value=0, max_value=100,
                             help="Recall: of the test fields that are this crop, the share the map labels correctly."),
                         "mapped": st.column_config.NumberColumn("Test fields mapped as it"),
                         "support": st.column_config.NumberColumn("Surveyed as it")})
        weak = pc[(pc.mapped >= 5) & (pc.precision < 50)]
        note("Read the first column as 'how far to trust a field labelled with this crop'. "
             + (" ".join(f"Treat {r.crop.lower()} with care: of {r.mapped} test fields mapped as {r.crop.lower()}, "
                         f"only {r.precision:.0f}% were." for r in weak.itertuples())
                if len(weak) else "Every crop the map labels five or more times is right more often than not."))

    with st.expander("Model evidence for the FYP report", icon=":material/science:"):
        evidence(S, colors)


def evidence(S: dict, colors: dict):
    """Confusion matrix, benchmark, chlorophyll ablation and feature importance (all measured)."""
    M = S["model"]
    cv, local = M["district_cv"], M.get("local") or {}
    src = local if local else cv
    st.markdown(f"Trained on **{M['n_train']:,}** fields from the Asian Development Bank crop-type survey "
                f"({M['districts']} districts, {S['name'].split()[0]} 2022-23). Unseen-district scores: accuracy "
                f"{cv['overall_accuracy']:.1%}, macro-F1 {cv['macro_f1']:.2f}"
                + (f"; {local['district']}: accuracy {local['overall_accuracy']:.1%}, macro-F1 {local['macro_f1']:.2f}."
                   if local else "."))
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("**Which crops get mixed up**")
        cm = src["confusion"]
        labs = cm["labels"]
        m = np.array(cm["matrix"], float)
        rowp = m / np.maximum(m.sum(1, keepdims=True), 1)
        d = pd.DataFrame([dict(truth=a, predicted=b, n=int(m[i, j]), share=rowp[i, j])
                          for i, a in enumerate(labs) for j, b in enumerate(labs)])
        base = alt.Chart(d).encode(x=alt.X("predicted:N", sort=labs, title="Mapped as",
                                           axis=alt.Axis(labelAngle=-30, labelColor=TOKENS["ink"])),
                                   y=alt.Y("truth:N", sort=labs, title="Surveyed as",
                                           axis=alt.Axis(labelColor=TOKENS["ink"])))
        heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("share:Q", scale=alt.Scale(range=BLUES[:1] + BLUES[3:], domain=[0, 1]), legend=None),
            tooltip=[alt.Tooltip("truth:N", title="Surveyed"), alt.Tooltip("predicted:N", title="Mapped"),
                     alt.Tooltip("n:Q", title="Fields"), alt.Tooltip("share:Q", format=".0%", title="Share of row")])
        txt = base.mark_text(fontSize=12).encode(
            text=alt.Text("n:Q"), color=alt.condition("datum.share > 0.5", alt.value("white"), alt.value(TOKENS["ink"])))
        st.altair_chart((heat + txt).properties(height=34 * len(labs) + 60), alt="Confusion matrix")
        note("Each row is a surveyed crop; the dark diagonal is fields named correctly.")
    with c2:
        bench = M.get("benchmark")
        if bench:
            st.markdown("**Against published models, same test fields**")
            d = pd.DataFrame(bench)
            d["who"] = np.where(d.source == "this project", "This project", "Ali et al. 2026")
            srt = alt.EncodingSortField("macro_f1", order="descending")
            d["x0"] = d.macro_f1.min() - 0.01
            dom = [d.macro_f1.min() - 0.01, min(1, d.macro_f1.max() + 0.02)]
            ch = alt.Chart(d).mark_circle(size=130, opacity=1, stroke="white", strokeWidth=1.5).encode(
                x=alt.X("macro_f1:Q", title="Macro-F1 (higher is better)", scale=alt.Scale(zero=False, nice=False, domain=dom),
                        axis=alt.Axis(labelColor=TOKENS["muted"], titleColor=TOKENS["muted"], gridColor=TOKENS["grid"])),
                y=alt.Y("model:N", sort=srt, title=None,
                        axis=alt.Axis(labelLimit=260, labelOverlap=False, labelColor=TOKENS["ink"])),
                color=alt.Color("who:N", title=None, legend=alt.Legend(orient="top", labelColor=TOKENS["ink"]),
                                scale=alt.Scale(domain=["This project", "Ali et al. 2026"],
                                                range=[TOKENS["primary"], TOKENS["faint"]])),
                tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("who:N", title="By"),
                         alt.Tooltip("macro_f1:Q", format=".3f", title="Macro-F1"),
                         alt.Tooltip("overall_accuracy:Q", format=".1%", title="Accuracy")])
            rule = alt.Chart(d).mark_rule(strokeWidth=1, color=TOKENS["border"]).encode(
                x="x0:Q", x2="macro_f1:Q", y=alt.Y("model:N", sort=srt))
            lab = alt.Chart(d).mark_text(align="left", dx=10, fontSize=12, color=TOKENS["ink"]).encode(
                x="macro_f1:Q", y=alt.Y("model:N", sort=srt), text=alt.Text("macro_f1:Q", format=".3f"))
            st.altair_chart((rule + ch + lab).properties(height=28 * len(d) + 30), alt="Benchmark against published models")
            note("Same held-out districts as the paper. Its models are deep networks trained on a GPU; this project's "
                 "are gradient-boosted trees, alone and averaged with a small temporal CNN, trained on a laptop CPU.")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        abl = M.get("ablation")
        if abl:
            st.markdown("**Does chlorophyll help?**")
            d = pd.DataFrame(abl)
            lab = {"broadband": "Visible, NIR, SWIR only", "rededge": "+ red-edge bands",
                   "chlorophyll": "+ chlorophyll indices"}
            d["features"] = d.feature_set.map(lab)
            long = d.melt(id_vars=["features"], value_vars=[c for c in ("cv_macro_f1", "local_macro_f1") if c in d],
                          var_name="test", value_name="macro_f1")
            long["test"] = long.test.map({"cv_macro_f1": "Unseen districts",
                                          "local_macro_f1": (M.get("local") or {}).get("district", "Local")})
            ch = alt.Chart(long).mark_bar(cornerRadiusEnd=3, height=12).encode(
                x=alt.X("macro_f1:Q", title="Macro-F1", axis=alt.Axis(labelColor=TOKENS["muted"], gridColor=TOKENS["grid"])),
                y=alt.Y("features:N", sort=list(lab.values()), title=None,
                        axis=alt.Axis(labelLimit=220, labelColor=TOKENS["ink"])),
                yOffset="test:N",
                color=alt.Color("test:N", title=None, scale=alt.Scale(range=[BLUES[2], BLUES[7]]),
                                legend=alt.Legend(orient="top", labelColor=TOKENS["ink"])),
                tooltip=[alt.Tooltip("features:N", title="Features"), alt.Tooltip("test:N", title="Test"),
                         alt.Tooltip("macro_f1:Q", format=".3f", title="Macro-F1")])
            st.altair_chart(ch.properties(height=190), alt="Macro-F1 with and without chlorophyll features")
            b = d.set_index("feature_set")
            gain = b.cv_macro_f1["chlorophyll"] - b.cv_macro_f1["broadband"]
            msg = f"Red-edge and chlorophyll features change macro-F1 by {gain:+.3f} in unseen districts"
            if "local_oa" in b:
                msg += (f" and accuracy in {(M.get('local') or {}).get('district', 'the local district')} by "
                        f"{(b.local_oa['chlorophyll'] - b.local_oa['broadband']) * 100:+.1f} points")
            note(msg + ". Same model and test fields, three feature sets.")
    with c2:
        st.markdown("**What the model looks at**")
        imp = pd.Series(M["importance_by_variable"]).rename("share").reset_index().rename(columns={"index": "variable"})
        fam = {"B5": "Red-edge", "B6": "Red-edge", "B7": "Red-edge", "B8A": "Red-edge", "CIre": "Chlorophyll index",
               "NDRE": "Chlorophyll index", "MTCI": "Chlorophyll index", "GCVI": "Chlorophyll index"}
        imp["family"] = imp.variable.map(fam).fillna("Visible / NIR / SWIR")
        imp = imp.head(12)
        ch = alt.Chart(imp).mark_bar(cornerRadiusEnd=3, height=12).encode(
            x=alt.X("share:Q", title="Share of model gain", axis=alt.Axis(format="%", labelColor=TOKENS["muted"],
                                                                         gridColor=TOKENS["grid"])),
            y=alt.Y("variable:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelColor=TOKENS["ink"])),
            color=alt.Color("family:N", title=None, legend=alt.Legend(orient="top", labelColor=TOKENS["ink"]),
                            scale=alt.Scale(domain=["Visible / NIR / SWIR", "Red-edge", "Chlorophyll index"],
                                            range=[TOKENS["faint"], BLUES[4], CROP_COLORS["Sugarcane"]])),
            tooltip=[alt.Tooltip("variable:N", title="Variable"), alt.Tooltip("family:N", title="Family"),
                     alt.Tooltip("share:Q", format=".1%", title="Share")])
        st.altair_chart(ch.properties(height=22 * len(imp) + 20), alt="Feature importance by variable")
        note("Share of the model's decisions that rest on each band or index.")
