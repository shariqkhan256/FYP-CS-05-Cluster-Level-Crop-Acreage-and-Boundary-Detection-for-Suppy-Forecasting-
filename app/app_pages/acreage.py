import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from common import load_table, mtime, require_run, run_files
from viz import (BLUES, CROP_COLORS, LETTERS, OTHER_COLOR, OTHER_LABEL, OUTSIDE_COLOR, TOKENS, UNASSIGNED, answer, field_map,
                 fill_by_category, group_color, hex_rgb, legend, note, season_image)

from cropacre import units
from cropacre.acreage.estimator import stratified_area_estimate
from cropacre.acreage.supply import harvest_curve, supply_projection

rd = require_run()
rf = run_files(rd)
strata, cfg = rf["strata"], rf["cfg"]
fields = load_table(str(rd / "fields_crop.gpkg"), mtime(rd / "fields_crop.gpkg"))
if fields is None or strata is None or not (rd / "reference_sample.csv").exists():
    st.warning("Run the pipeline's `sample` stage first.", title="No sample design yet")
    st.stop()


def stratum_name(s: str) -> str:
    if s.startswith("cluster_") and s[8:].lstrip("-").isdigit():
        i = int(s[8:])
        return f"Group {LETTERS[i]}" if 0 <= i < len(LETTERS) else s
    return {"non_field": "Outside fields"}.get(s, s)


def stratum_color(s: str) -> str:
    if s.startswith("cluster_") and s[8:].lstrip("-").isdigit():
        return group_color(int(s[8:]))
    if s in CROP_COLORS:
        return CROP_COLORS[s]
    return {OTHER_LABEL: OTHER_COLOR, "non_field": OUTSIDE_COLOR}.get(s, UNASSIGNED)


def stratum_key(fields: pd.DataFrame) -> pd.Series:
    """Same rule as cropacre.pipeline.strata_for: crop map if the croptype stage ran, else groups."""
    if "predicted_crop" in fields and fields["predicted_crop"].notna().any():
        return fields["predicted_crop"].fillna("unclassified").astype(str)
    return "cluster_" + fields["cluster"].fillna(-1).astype(int).astype(str)


areas = pd.Series(strata["areas_m2"])
W = areas / areas.sum()
sample = pd.read_csv(rd / "reference_sample.csv")
sample["stratum_name"] = sample["stratum"].map(stratum_name)

ref = None
filled_path = rd / "reference_sample_filled.csv"
if filled_path.exists():
    ref = pd.read_csv(filled_path)
supply_ready = all(cfg.get("supply", {}).get(k) for k in ("yield_per_acre_low", "yield_per_acre_high"))
n_crops = len([s_ for s_ in areas.index if s_ in CROP_COLORS])
answer("Final acreage is ready once VGreen checks the sample points" if ref is None else
       "Acreage corrected with VGreen's ground checks",
       [("pin_drop", f"{len(sample)} points to check, spread over {len(areas)} map classes"),
        ("straighten", f"{units.m2_to_acres(areas.sum()):,.0f} acres in the sampled area")])
note("A map always miscounts a little: some rice gets labelled cotton, some cotton rice. Checking a random sample of "
     "points on the ground measures those mistakes and corrects the acres, with a 95 % confidence range "
     "(the Olofsson et al. 2014 method used by FAO and NASA).")

# ----------------------------------------------------------------- workflow tracker (a real sequence)
steps = [("Map split into classes", True), (f"{len(sample)} sample points made", True),
         ("Field visit by VGreen", ref is not None), ("Corrected acres", ref is not None),
         ("Supply forecast", supply_ready)]
with st.container(horizontal=True, gap="small"):
    for i, (name, done) in enumerate(steps, 1):
        st.badge(f"{i}. {name}", icon=":material/check_circle:" if done else ":material/schedule:",
                 color="green" if done else "gray")

# ----------------------------------------------------------------- sample design
with st.container(border=True):
    st.subheader("Where to check", anchor=False)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        fields["stratum"] = stratum_key(fields)
        fields["stratum_name"] = fields["stratum"].map(stratum_name)
        fields["point"] = "–"
        colors = {stratum_name(s): stratum_color(s) for s in areas.index}
        pts = sample[["sample_id", "stratum_name", "field_id", "lon", "lat"]].copy()
        pts["field_id"] = pts["field_id"].fillna(-1).astype(int).astype(str).replace("-1", "outside")
        pts["point"] = "#" + pts["sample_id"].astype(str)
        pts["color"] = [hex_rgb(colors.get(s, UNASSIGNED)) for s in pts["stratum_name"]]
        layer = pdk.Layer("ScatterplotLayer", id="points", data=pts, get_position=["lon", "lat"],
                          get_fill_color="color", get_line_color=[255, 255, 255], stroked=True,
                          line_width_min_pixels=2, get_radius=22, radius_min_pixels=5, pickable=True)
        field_map(rd, fields=fields, fill=fill_by_category(fields, "stratum_name", colors, 70),
                  background=season_image(str(rd), mtime(rd / "rgb.png")), extra_layers=[layer], height=470,
                  key="a_map",
                  tooltip={"Point": "point", "Stratum": "stratum_name", "Field": "field_id"},
                  alt="Field-check sample points over the crop-group strata")
        legend([(k, v) for k, v in colors.items()], title="Map classes")
        note("Each dot is one point to visit, coloured by the crop the map shows there.")
    with right:
        tbl = pd.DataFrame({"stratum": areas.index, "Map class": [stratum_name(s) for s in areas.index],
                            "Mapped acres": units.m2_to_acres(areas.values), "Share": (W.values * 100).round(0)})
        tbl = tbl.merge(sample.groupby("stratum").size().rename("Points").reset_index(), on="stratum", how="left")
        st.dataframe(tbl.drop(columns="stratum"), hide_index=True, width="stretch",
                     alt="Map classes, mapped area and sample points",
                     column_config={"Map class": st.column_config.TextColumn("Map class", width=150),
                                    "Mapped acres": st.column_config.NumberColumn("Acres", format="%,.0f", width=66),
                                    "Share": st.column_config.NumberColumn("Share", format="%d%%", width=58),
                                    "Points": st.column_config.NumberColumn("Points", width=58)})
        st.markdown("**For VGreen field staff**  \n"
                    "1. Download the sheet. Each row has a Google Maps link.  \n"
                    "2. Walk to the point and note the crop growing in that field.  \n"
                    "3. Write it in the `reference_crop` column (same spelling every time) and upload it below.")
        with st.container(horizontal=True):
            st.download_button("Field sheet (CSV)", (rd / "reference_sample.csv").read_bytes(), "reference_sample.csv",
                               mime="text/csv", icon=":material/download:")
        by_crop = any(s_ in CROP_COLORS for s_ in areas.index)
        note((f"Classes follow the crop map ({n_crops} crops and '{OTHER_LABEL}'); " if by_crop else
              "Classes follow the growth-pattern groups; ")
             + "'Outside fields' catches crops the boundary step missed.")

# ----------------------------------------------------------------- precision planner
with st.expander("How many points are needed? (precision planner)", icon=":material/tune:"):
    note("Enter the share of each map class you expect to be the target crop. The expected 95 % CI of the "
               "target-crop area follows from Olofsson et al. (2014) eq. 10; nothing is simulated.")
    plan = pd.DataFrame({"Map class": [stratum_name(s) for s in areas.index], "Expected target share": 0.5})
    plan = st.data_editor(plan, hide_index=True, disabled=["Map class"], key="plan_editor",
                          column_config={"Expected target share": st.column_config.NumberColumn(
                              min_value=0.0, max_value=1.0, step=0.05, format="%.2f")})
    p = plan["Expected target share"].fillna(0).to_numpy()
    A_ac = units.m2_to_acres(areas.sum())
    rows = []
    for n in range(40, 1001, 20):
        nh = np.maximum(2, np.round(n * W.values))
        se = np.sqrt(np.sum(W.values ** 2 * p * (1 - p) / (nh - 1)))
        rows.append(dict(points=n, ci=1.96 * se * A_ac))
    pl = pd.DataFrame(rows)
    cur = pl.iloc[(pl.points - len(sample)).abs().argmin()]
    line = alt.Chart(pl).mark_line(color=BLUES[4], strokeWidth=2.2).encode(
        x=alt.X("points:Q", title="Total sample points"),
        y=alt.Y("ci:Q", title="Expected ± acres (95 % CI)", axis=alt.Axis(gridOpacity=0.4)),
        tooltip=[alt.Tooltip("points:Q", title="Points"), alt.Tooltip("ci:Q", format=",.0f", title="± acres")])
    dot = alt.Chart(pd.DataFrame([cur])).mark_point(filled=True, size=90, color=TOKENS["ink"]).encode(x="points:Q", y="ci:Q")
    lab = dot.mark_text(align="left", dx=8, dy=-8, color=TOKENS["ink"]).encode(text=alt.value(f"current design: {len(sample)} points"))
    st.altair_chart((line + dot + lab).properties(height=240), alt="Expected confidence interval width versus sample size")

# ----------------------------------------------------------------- estimate
with st.container(border=True):
    st.subheader("Corrected acres", anchor=False)
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    up = c1.file_uploader("Upload the filled field sheet (CSV)", type=["csv"],
                          help="The downloaded sheet with the `reference_crop` column filled in; keep the `stratum` "
                               "column as it is.")
    demo = c2.toggle("Preview with a simulated sheet", key="a_demo",
                     help="Demo only: pretends field staff agreed with the map at 90 % of points. Use it to show the "
                          "workflow before real field data exists. Never report these numbers.")
    simulated = False
    if up is not None:
        ref = pd.read_csv(up)
    elif ref is None and demo:
        rng = np.random.default_rng(1)
        ref = sample.copy()
        lab = ref["stratum"].astype(str).copy()  # stratum codes, so classes line up with map strata
        flip = rng.random(len(ref)) < 0.10
        choices = sorted(lab.unique())
        lab[flip] = [rng.choice([c for c in choices if c != v]) for v in lab[flip]]
        ref["reference_crop"] = lab
        simulated = True
    if ref is None:
        st.info("Waiting for the filled field sheet from VGreen. Acreage is only reported once ground checks "
                "exist, because the map alone cannot tell how much it over- or under-counts.",
                title="No ground checks yet", icon=":material/hourglass_empty:")
        st.stop()
    if simulated:
        st.warning("These numbers come from a **simulated** field sheet (90 % agreement). They demonstrate the "
                   "method only and must not be reported.", title="Simulated preview", icon=":material/science:")
    ref = ref[ref["reference_crop"].notna() & (ref["reference_crop"].astype(str).str.strip() != "")].copy()
    ref["reference_crop"] = ref["reference_crop"].astype(str).str.strip()
    try:
        est = stratified_area_estimate(ref["stratum"].values, ref["reference_crop"].values, strata["areas_m2"])
    except ValueError as exc:
        st.error(str(exc), title="Not enough reference points")
        st.stop()
    summ = est.summary("acres").reset_index().rename(columns={"index": "class"})
    summ["class_name"] = summ["class"].map(lambda c: stratum_name(c) if c in areas.index else c)
    crops = summ["class"].tolist()
    target = cfg.get("crop", {}).get("target_crop")
    crop = st.selectbox("Crop", crops, index=crops.index(target) if target in crops else 0,
                        format_func=lambda c: stratum_name(c) if c in areas.index else c)
    r = summ.set_index("class").loc[crop]
    tag = " (simulated)" if simulated else ""
    with st.grid(4, gap="small"):
        st.metric(f"Adjusted area{tag}", f"{r.adjusted_acres:,.0f} ac", border=True, height="stretch",
                  help=f"Map count was {r.mapped_acres:,.0f} acres.")
        st.metric("95 % confidence interval", f"{r.ci95_low_acres:,.0f} – {r.ci95_high_acres:,.0f}", border=True,
                  height="stretch")
        st.metric("Precision", f"± {100 * 1.96 * r.se_acres / max(r.adjusted_acres, 1e-9):.0f} %", border=True,
                  height="stretch")
        st.metric("Overall map accuracy", f"{est.overall_accuracy:.0%}", border=True, height="stretch",
                  help=f"± {1.96 * est.overall_se:.1%} (95 % CI)")
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        long = summ.melt(id_vars=["class_name", "ci95_low_acres", "ci95_high_acres"],
                         value_vars=["mapped_acres", "adjusted_acres"], var_name="kind", value_name="acres")
        long["kind"] = long["kind"].map({"mapped_acres": "Map count", "adjusted_acres": "Adjusted (with 95 % CI)"})
        y = alt.Y("class_name:N", title=None, axis=alt.Axis(labelFontWeight="bold"))
        bars = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=14).encode(
            x=alt.X("acres:Q", title=f"Acres{tag}", axis=alt.Axis(gridOpacity=0.4)), y=y, yOffset=alt.YOffset("kind:N", sort=["Map count", "Adjusted (with 95 % CI)"]),
            color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Map count", "Adjusted (with 95 % CI)"],
                                            range=[BLUES[3], BLUES[7]])),
            tooltip=[alt.Tooltip("class_name:N", title="Class"), alt.Tooltip("kind:N", title=""),
                     alt.Tooltip("acres:Q", format=",.0f")])
        err = alt.Chart(summ).mark_errorbar(ticks=True, thickness=2, color=TOKENS["ink"]).encode(
            x=alt.X("ci95_low_acres:Q", title=""), x2="ci95_high_acres:Q", y=y)
        st.altair_chart((bars + err).properties(height=60 + 60 * len(summ)),
                        alt="Map count versus error-adjusted acres with 95 % confidence intervals")
        note("Light bar: what the map counted. Dark bar: acres after correcting with the ground checks; the black "
             "whisker is the 95 % range.")
    with c2:
        st.dataframe(summ[["class_name", "users_accuracy", "producers_accuracy"]], hide_index=True,
                     alt="User's and producer's accuracy per class", column_config={
                         "class_name": "Class",
                         "users_accuracy": st.column_config.ProgressColumn("User's acc.", format="percent", min_value=0, max_value=1,
                                                                           help="Of points mapped as this class, share that really are."),
                         "producers_accuracy": st.column_config.ProgressColumn("Producer's acc.", format="percent", min_value=0, max_value=1,
                                                                               help="Of points that really are this class, share the map caught.")})
        cm = est.error_matrix_counts.reset_index().melt(id_vars=est.error_matrix_counts.index.name or "index",
                                                        var_name="reference", value_name="n")
        cm.columns = ["map", "reference", "n"]
        cm["map"] = cm["map"].map(lambda c: stratum_name(c) if c in areas.index else c)
        cm["reference"] = cm["reference"].map(lambda c: stratum_name(c) if c in areas.index else c)
        heat = alt.Chart(cm).mark_rect(cornerRadius=3).encode(
            x=alt.X("reference:N", title="Ground truth", axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("map:N", title="Map stratum"),
            color=alt.Color("n:Q", scale=alt.Scale(range=[BLUES[0], BLUES[7]]), legend=None),
            tooltip=["map", "reference", "n"])
        txt = heat.mark_text(fontSize=12).encode(text="n:Q", color=alt.condition("datum.n > 40", alt.value("white"),
                                                                                  alt.value(TOKENS["ink"])))
        st.altair_chart((heat + txt).properties(height=200), alt="Error matrix of sample counts")

# ----------------------------------------------------------------- supply
with st.container(border=True):
    st.subheader("Supply forecast", anchor=False)
    note("When the crop comes off the fields: each field's own green-up date plus VGreen's days to harvest. How much: "
         "corrected acres times VGreen's yield range. Yields come from VGreen; nothing is assumed.")
    sc = cfg.get("supply", {})
    unit = sc.get("yield_unit", "maund")
    with st.form("supply"):
        c1, c2, c3, c4 = st.columns(4)
        dmin = c1.number_input("Days green-up → harvest (min)", 1, 400, value=sc.get("days_emergence_to_harvest_min"),
                               placeholder="from VGreen")
        dmax = c2.number_input("Days green-up → harvest (max)", 1, 400, value=sc.get("days_emergence_to_harvest_max"),
                               placeholder="from VGreen")
        ylo = c3.number_input(f"Yield per acre, low ({unit})", 0.0, value=sc.get("yield_per_acre_low"),
                              placeholder="from VGreen")
        yhi = c4.number_input(f"Yield per acre, high ({unit})", 0.0, value=sc.get("yield_per_acre_high"),
                              placeholder="from VGreen")
        go = st.form_submit_button("Compute supply signal", icon=":material/calculate:", type="primary")
    if go and None in (dmin, dmax, ylo, yhi):
        st.warning("All four values must come from VGreen.", title="Missing inputs")
    elif go:
        share = (est.error_matrix_counts[crop] / est.error_matrix_counts.sum(axis=1)).to_dict() \
            if crop in est.error_matrix_counts else {}
        key = stratum_key(fields)
        f = fields.assign(w_acres=fields["acres"] * key.map(share).fillna(0))
        curve = harvest_curve(f[f.w_acres > 0], cfg["season"]["start"], int(dmin), int(max(dmin, dmax)),
                              weight_col="w_acres")
        if curve.empty:
            st.warning("No fields with a detected green-up date carry this crop.")
        else:
            proj, tot = supply_projection(curve, r.adjusted_acres, r.ci95_low_acres, r.ci95_high_acres, ylo, yhi)
            with st.grid(3, gap="small"):
                st.metric(f"Expected supply{tag}", f"{tot['supply_mid']:,.0f} {unit}", border=True)
                st.metric("Range", f"{tot['supply_low']:,.0f} – {tot['supply_high']:,.0f}", border=True,
                          help="95 % area CI × yield range")
                st.metric("Peak harvest week", tot["peak_week"], border=True)
            band = alt.Chart(proj).mark_area(opacity=0.2, color=BLUES[4]).encode(
                x=alt.X("week:T", title=None), y=alt.Y("supply_low:Q", title=f"Weekly supply ({unit})"),
                y2="supply_high:Q")
            mid = alt.Chart(proj).mark_line(color=BLUES[4], strokeWidth=2.2, point=True).encode(
                x="week:T", y="supply_mid:Q",
                tooltip=[alt.Tooltip("week:T", format="%d %b"), alt.Tooltip("supply_mid:Q", format=",.0f", title="Mid"),
                         alt.Tooltip("supply_low:Q", format=",.0f", title="Low"),
                         alt.Tooltip("supply_high:Q", format=",.0f", title="High")])
            st.altair_chart((band + mid).properties(height=260), alt="Weekly expected harvest supply with range")
