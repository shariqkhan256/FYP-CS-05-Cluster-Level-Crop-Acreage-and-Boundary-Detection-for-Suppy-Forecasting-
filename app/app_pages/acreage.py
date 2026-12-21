"""Acreage & supply: the map count now, corrected acres with a 95 % range once the field check is in, then the
harvest supply. Real data only: corrected acres come from the area's field-check answers, never from a
simulation."""

import altair as alt
import pandas as pd
import streamlit as st

from common import load_table, mtime, require_run, run_files
import croptype_view
import fieldcheck as fc
from viz import BLUES, CROP_COLORS, TOKENS, answer, empty_state, note

from cropacre.acreage.estimator import stratified_area_estimate
from cropacre.acreage.supply import harvest_curve, supply_projection

rd = require_run()
rf = run_files(rd)
strata, cfg = rf["strata"], rf["cfg"]
fields = load_table(str(rd / "fields_crop.gpkg"), mtime(rd / "fields_crop.gpkg"))
if fields is None:
    empty_state("No crop map yet", "Acres are counted from the crop map, which the pipeline builds after the field "
                "boundaries. Follow this area's progress under Areas.", icon="pending", page="app_pages/areas.py",
                label="Open Areas")
    st.stop()
cur = croptype_view.current(rd)
sheet = fc.load_sheet(rd)


def both(items: list[str], word: str = "and") -> str:
    xs = [x.lower() for x in items]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {word} {xs[-1]}"

# ------------------------------------------------------------------ corrected estimate, if the field check allows
est, why_not = None, None
if sheet is None or strata is None:
    why_not = "no sample"
else:
    ref = sheet[fc.checked(sheet)]
    if ref.empty:
        why_not = "no answers"
    else:
        try:
            est = stratified_area_estimate(ref["stratum"].values, ref["reference_crop"].astype(str).values,
                                           strata["areas_m2"])
        except ValueError:
            per = ref.groupby("stratum").size().reindex(list(strata["areas_m2"]), fill_value=0)
            why_not = "short: " + ", ".join(fc.stratum_name(s) for s in per[per < 2].index)
summ_est = None
if est is not None:
    summ_est = est.summary("acres").reset_index().rename(columns={"index": "class"})
    summ_est["class_name"] = summ_est["class"].map(fc.stratum_name)

# ------------------------------------------------------------------ answer
if cur:
    summ, preds, S = cur
    P = croptype_view.with_class(preds[S["key"]], fields)
    by = croptype_view.acres_by_class(P)
    crops = [c for c in by.index if c in CROP_COLORS]
if summ_est is not None:
    top = summ_est[summ_est["class"].isin(CROP_COLORS)].sort_values("adjusted_acres", ascending=False)
    t = (top if len(top) else summ_est).iloc[0]
    answer(f"{t.class_name}: {t.adjusted_acres:,.0f} acres (95 % range {t.ci95_low_acres:,.0f}–{t.ci95_high_acres:,.0f})",
           [("fact_check", f"Corrected with {int(fc.checked(sheet).sum())} ground-checked points")])
elif cur:
    answer(f"{S['name']}: {crops[0].lower()} {by.acres[crops[0]]:,.0f} acres on the map",
           [("pending", "Map counts until the field check is in")])
else:
    answer(f"{fields.acres.sum():,.0f} acres of cropland mapped", [("pending", "Crop names need the crop-type step")])

# ------------------------------------------------------------------ 1. map count
with st.container(border=True):
    st.subheader("Map count" + (f", {S['name']}" if cur else ""), anchor=False)
    if cur:
        local = S["model"].get("local") or {}
        prec = {r["crop"]: r["precision"] for r in local.get("per_class") or []}
        d = by.reset_index().rename(columns={"class": "crop"})
        d["share"] = 100 * d.acres / d.acres.sum()
        d["trust"] = 100 * d.crop.map(prec)
        st.dataframe(d[["crop", "acres", "fields", "share", "trust"]], hide_index=True, width="stretch",
                     alt=f"Mapped acres per crop, {S['name']}", column_config={
                         "crop": "Crop", "acres": st.column_config.NumberColumn("Acres", format="%,.0f"),
                         "fields": st.column_config.NumberColumn("Fields", format="%,d"),
                         "share": st.column_config.NumberColumn("Share", format="%.0f%%"),
                         "trust": st.column_config.ProgressColumn(
                             "Right when mapped", format="%.0f%%", width="small",
                             min_value=0, max_value=100,
                             help=f"Of the surveyed {local.get('district', 'test')} fields the model mapped as this crop "
                                  "(model trained without that district), the share that really were. Low means the "
                                  "map over-counts the crop.")})
        weak = [c for c in crops if c in prec and prec[c] < 0.5]
        note("Each field's crop as read from the satellite, added up. A map always miscounts a little, which is "
             "what the field check corrects."
             + (f" Treat {both(weak)} with care: in the test, fewer than half the fields mapped as "
                f"{both(weak, 'or')} really were." if weak else ""))
    else:
        empty_state("Crop names not identified yet", "Acres per crop need the crop-type step: "
                    "`python -m cropacre.pipeline --config <config> --stages croptype sample`.", icon="eco",
                    border=False)

# ------------------------------------------------------------------ 2. corrected acres
with st.container(border=True):
    st.subheader("Corrected acres", anchor=False)
    if est is None:
        msg = {"no sample": "The field-check sample hasn't been drawn yet (the pipeline's `sample` step).",
               "no answers": f"None of the {len(sheet) if sheet is not None else 0} sample points has been checked "
                             "yet."}.get(why_not, "Each map class needs at least two checked points; still short in: "
                                                  f"{why_not[7:] if why_not else ''}.")
        empty_state("Waiting for the field check",
                    msg + " Corrected acres, with a 95 % range, appear here as soon as enough points are checked. "
                    "The map alone can't tell how much it over- or under-counts.", icon="hourglass_empty",
                    page="app_pages/field_check.py", label="Open the field check", border=False)
    else:
        map_season = croptype_view.default_season(cur[0]) if cur else None
        if cur and map_season["key"] != S["key"]:
            st.info(f"The field check was drawn on the {map_season['name']} crop map, so corrected acres are for "
                    f"{map_season['name']}.", icon=":material/info:")
        options = summ_est["class"].tolist()
        target = cfg.get("crop", {}).get("target_crop")
        crop = st.selectbox("Crop", options, index=options.index(target) if target in options else 0,
                            format_func=fc.stratum_name, key="ac_crop")
        r = summ_est.set_index("class").loc[crop]
        with st.grid(4, gap="small"):
            st.metric("Corrected acres", f"{r.adjusted_acres:,.0f}", border=True, height="stretch",
                      help=f"The map counted {r.mapped_acres:,.0f} acres.")
            st.metric("95 % range", f"{r.ci95_low_acres:,.0f} – {r.ci95_high_acres:,.0f}", border=True,
                      height="stretch")
            st.metric("Precision", f"± {100 * 1.96 * r.se_acres / max(r.adjusted_acres, 1e-9):.0f} %", border=True,
                      height="stretch")
            st.metric("Map accuracy", f"{est.overall_accuracy:.0%}", border=True, height="stretch",
                      help=f"± {1.96 * est.overall_se:.1%} (95 %), from the checked points.")
        long = summ_est.melt(id_vars=["class_name"], value_vars=["mapped_acres", "adjusted_acres"], var_name="kind",
                             value_name="acres")
        long["kind"] = long["kind"].map({"mapped_acres": "Map count", "adjusted_acres": "Corrected (95 % range)"})
        y = alt.Y("class_name:N", title=None, axis=alt.Axis(labelColor=TOKENS["ink"], labelLimit=200))
        bars = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=12).encode(
            x=alt.X("acres:Q", title="Acres", axis=alt.Axis(gridColor=TOKENS["grid"], labelColor=TOKENS["muted"])),
            y=y, yOffset=alt.YOffset("kind:N", sort=["Map count", "Corrected (95 % range)"]),
            color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top", labelColor=TOKENS["ink"]),
                            scale=alt.Scale(domain=["Map count", "Corrected (95 % range)"], range=[BLUES[2], BLUES[7]])),
            tooltip=[alt.Tooltip("class_name:N", title="Class"), alt.Tooltip("kind:N", title=" "),
                     alt.Tooltip("acres:Q", format=",.0f", title="Acres")])
        err = alt.Chart(summ_est).mark_errorbar(ticks=True, thickness=2, color=TOKENS["ink"]).encode(
            x=alt.X("ci95_low_acres:Q", title=""), x2="ci95_high_acres:Q", y=y)
        st.altair_chart((bars + err).properties(height=40 + 44 * len(summ_est)),
                        alt="Map count against corrected acres with 95 % ranges")
        note("Light bar: what the map counted. Dark bar: acres after correcting with the ground checks; the whisker is "
             "the 95 % range (Olofsson et al. 2014, the method FAO and NASA use).")
        with st.expander("Map accuracy per class (from the checked points)", icon=":material/fact_check:"):
            st.dataframe(summ_est[["class_name", "users_accuracy", "producers_accuracy"]], hide_index=True,
                         width="stretch", alt="User's and producer's accuracy per class", column_config={
                             "class_name": "Class",
                             "users_accuracy": st.column_config.ProgressColumn(
                                 "Right when the map says it", format="percent", min_value=0, max_value=1),
                             "producers_accuracy": st.column_config.ProgressColumn(
                                 "Found by the map", format="percent", min_value=0, max_value=1)})

# ------------------------------------------------------------------ 3. supply
with st.container(border=True):
    st.subheader("Supply forecast", anchor=False)
    if est is None:
        empty_state("Needs corrected acres and VGreen's yields",
                    "When the crop comes off the fields comes from each field's own green-up date plus VGreen's days "
                    "to harvest; how much is corrected acres times VGreen's yield range. Nothing is assumed, so this "
                    "opens once the field check gives corrected acres.", icon="local_shipping", border=False)
    else:
        sc = cfg.get("supply", {})
        unit = sc.get("yield_unit", "maund")
        note(f"For {fc.stratum_name(crop)}. Days and yields come from VGreen; nothing is assumed.")
        with st.form("supply"):
            c1, c2, c3, c4 = st.columns(4)
            dmin = c1.number_input("Days green-up → harvest (min)", 1, 400,
                                   value=sc.get("days_emergence_to_harvest_min"), placeholder="from VGreen")
            dmax = c2.number_input("Days green-up → harvest (max)", 1, 400,
                                   value=sc.get("days_emergence_to_harvest_max"), placeholder="from VGreen")
            ylo = c3.number_input(f"Yield per acre, low ({unit})", 0.0, value=sc.get("yield_per_acre_low"),
                                  placeholder="from VGreen")
            yhi = c4.number_input(f"Yield per acre, high ({unit})", 0.0, value=sc.get("yield_per_acre_high"),
                                  placeholder="from VGreen")
            go = st.form_submit_button("Forecast supply", icon=":material/calculate:", type="primary")
        if go and None in (dmin, dmax, ylo, yhi):
            st.warning("All four values must come from VGreen.", title="Missing inputs", icon=":material/edit:")
        elif go:
            share = (est.error_matrix_counts[crop] / est.error_matrix_counts.sum(axis=1)).to_dict() \
                if crop in est.error_matrix_counts else {}
            key = fc.stratum_key(fields)
            f = fields.assign(w_acres=fields["acres"] * key.map(share).fillna(0))
            curve = harvest_curve(f[f.w_acres > 0], cfg["season"]["start"], int(dmin), int(max(dmin, dmax)),
                                  weight_col="w_acres")
            if curve.empty:
                st.warning("No field with a detected green-up date carries this crop.", icon=":material/warning:")
            else:
                proj, tot = supply_projection(curve, r.adjusted_acres, r.ci95_low_acres, r.ci95_high_acres, ylo, yhi)
                with st.grid(3, gap="small"):
                    st.metric("Expected supply", f"{tot['supply_mid']:,.0f} {unit}", border=True)
                    st.metric("Range", f"{tot['supply_low']:,.0f} – {tot['supply_high']:,.0f}", border=True,
                              help="95 % acreage range × yield range")
                    st.metric("Peak harvest week", tot["peak_week"], border=True)
                band = alt.Chart(proj).mark_area(opacity=0.2, color=BLUES[4]).encode(
                    x=alt.X("week:T", title=None), y=alt.Y("supply_low:Q", title=f"Weekly supply ({unit})"),
                    y2="supply_high:Q")
                mid = alt.Chart(proj).mark_line(color=BLUES[6], strokeWidth=2, point=True).encode(
                    x="week:T", y="supply_mid:Q",
                    tooltip=[alt.Tooltip("week:T", format="%d %b", title="Week"),
                             alt.Tooltip("supply_mid:Q", format=",.0f", title="Expected"),
                             alt.Tooltip("supply_low:Q", format=",.0f", title="Low"),
                             alt.Tooltip("supply_high:Q", format=",.0f", title="High")])
                st.altair_chart((band + mid).properties(height=260), alt="Weekly expected harvest supply with range")

# ------------------------------------------------------------------ how areas are measured
with st.expander("How field areas are measured", icon=":material/straighten:"):
    g = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
    st.markdown(f"Every field is measured on the curved Earth (geodesic) and checked two other ways. The flat-map "
                f"result differs by **{g.utm_vs_geodesic_pct.abs().mean():.2f} %**, which is the map projection's "
                f"known scale factor ({g.utm_k2_expected_pct.mean():.3f} %).")
    if (rd / "area_crosscheck.csv").exists():
        cc = pd.read_csv(rd / "area_crosscheck.csv")
        cc["method"] = cc["method"].map({"geodesic": "Curved Earth (used)", "utm": "Flat map (UTM)",
                                         "raster": "Counting 10 m pixels"}).fillna(cc["method"])
        st.dataframe(cc, hide_index=True, width="stretch", alt="Total area by measurement method", column_config={
            "method": st.column_config.TextColumn("Method", width="medium"),
            "total_m2": st.column_config.NumberColumn("Square metres", format="%,.0f"),
            "total_acres": st.column_config.NumberColumn("Acres", format="%,.1f"),
            "diff_vs_geodesic_pct": st.column_config.NumberColumn("Difference", format="%+.3f %%"),
            "note": st.column_config.TextColumn("Note", width="large")})
    note(f"Counting 10 m pixels is off by {g.raster_vs_geodesic_pct.abs().mean():.1f} % per field on average (border "
         "pixels are only partly inside), so acres come from the field outline, not from pixels.")
