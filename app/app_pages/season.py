import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, load_table, mtime, require_run, run_files
import croptype_view
from viz import (CROP_COLORS, GREENS, MONTHS, STATUS_COLORS, TOKENS, answer, field_map, fill_by_category, fmt_date,
                 legend, note, ramp_legend, season_products)

rd = require_run()
rf = run_files(rd)
if not (rd / "s2_cube.npz").exists():
    st.title("No satellite images for this run", anchor=False)
    st.info("Run the pipeline's `ingest` stage.", title="No imagery", icon=":material/hourglass_empty:")
    st.stop()
with st.spinner("Preparing monthly satellite images (first visit only, about a minute)…"):
    sp = season_products(str(rd), mtime(rd / "s2_cube.npz"))
fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
ct = croptype_view.load(rd)
year = int(rf["meta"]["start"][:4])

months = [m for m in sp["months"] if m["n_dates"]]
names = [MONTHS[m["month"] - 1] for m in months]
by_name = dict(zip(names, months))
pick = st.session_state.get("season_month") or ("Mar" if "Mar" in names else names[0])
m = by_name[pick]
prev = months[names.index(pick) - 1] if names.index(pick) > 0 else None


def season_for(month: int):
    """The crop-type season whose window holds this month of the run's year, if any."""
    if not ct:
        return None
    key = f"{year}_{month:02d}"
    return next((S for S in ct[0]["seasons"] if key in S["months"]), None)


S = season_for(m["month"])
answer(f"{pick} {year}: {m['green_share']:.0%} of cropland is green",
       [("satellite_alt", f"{m['n_dates']} cloud-free image{'s' if m['n_dates'] != 1 else ''}: "
                          + ", ".join(fmt_date(d)[:-5] for d in m["dates"])),
        ("eco", f"Season: {S['name']}" if S else "Between seasons")])

with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    st.select_slider("Month", names, value=pick, key="season_month", width=520)
    opts = ["Greenness", "True colour"] + (["Crops"] if S else [])
    view = st.segmented_control("Show", opts, default="Greenness", key="season_view") or "Greenness"
    if view not in opts:
        view = "Greenness"

left, right = st.columns([3, 1], gap="medium")
with left, st.container(border=True):
    if view == "Crops" and S:
        P = croptype_view.with_class(ct[1][S["key"]], fields)
        colors = {**CROP_COLORS, **STATUS_COLORS}
        field_map(rd, fields=P, fill=fill_by_category(P, "class", colors, 150), background=m["rgb"], height=520,
                  key=f"season_map_ct_{S['key']}", tooltip={"Field": "field_id", "Crop": "class", "Acres": "acres"},
                  alt=f"{S['name']} crops over the {pick} satellite image")
        legend([(c, colors[c]) for c in croptype_view.acres_by_class(P).index], title=S["name"])
    else:
        green = view == "Greenness"
        field_map(rd, fields=fields, background=m["ndvi"] if green else m["rgb"], height=520, key="season_map",
                  outline=(30, 30, 30, 90) if green else (255, 255, 255, 120),
                  tooltip={"Field": "field_id", "Acres": "acres"}, alt=f"{view} image for {pick}")
        if green:
            ramp_legend(GREENS, 0.05, 0.9, "Greenness", low="bare soil", high="dense crop")
        else:
            note("Median of the month's cloud-free Sentinel-2 images; white lines are field boundaries.")

with right:
    d_share = None if prev is None else round(100 * (m["green_share"] - prev["green_share"]))
    st.metric("Green cropland", f"{m['green_share']:.0%}",
              None if d_share is None else (0 if d_share == 0 else f"{d_share:+d} pts"), border=True,
              delta_description="vs previous month",
              help="Share of cropland with greenness (NDVI) above 0.5: an actively growing crop canopy.")
    nd_prev = None if prev is None else round(m["ndvi_mean"] - prev["ndvi_mean"], 2)
    st.metric("Average greenness", f"{m['ndvi_mean']:.2f}", None if nd_prev is None else (0 if nd_prev == 0 else nd_prev),
              border=True, delta_description="vs previous month",
              help="Mean NDVI of all cropland: about 0.1 for bare soil, 0.8 or more for a dense crop.")
    with st.container(border=True):
        st.markdown("**Growing this month**")
        mid = pd.Timestamp(year, m["month"], 15)
        if ct:
            cal = croptype_view.crop_calendar(ct[0], ct[1], fields)
            active = cal[(cal.start <= mid) & (cal.end >= mid)].sort_values("acres", ascending=False)
            if active.empty:
                note("No crop is in its green window: mostly bare or harvested fields.")
            for r in active.itertuples():
                stage = "still growing" if mid < r.peak else "ripening or harvest"
                st.markdown(f":material/eco: **{r.crop}**: {stage}")
        else:
            bundle = crop_bundle(rd)
            cal = bundle[3] if bundle is not None else pd.DataFrame()
            active = cal[(cal.start <= mid) & (cal.end >= mid)] if not cal.empty else cal
            if active.empty:
                note("No growth-pattern group is in its green window this month.")
            for r in active.itertuples():
                st.markdown(f":material/eco: **{r.label}** ({r.season}): "
                            f"{'still growing' if mid < r.peak else 'ripening or harvest'}")

with st.container(border=True):
    st.subheader("Green cropland through the year", anchor=False)
    ms = pd.DataFrame([dict(month=MONTHS[x["month"] - 1], order=x["month"], green=x["green_share"],
                            sel=MONTHS[x["month"] - 1] == pick) for x in months])
    bar = alt.Chart(ms).mark_bar(cornerRadiusEnd=4, width=24).encode(
        x=alt.X("month:N", sort=alt.SortField("order"), title=None,
                axis=alt.Axis(labelAngle=0, labelColor=TOKENS["ink"], ticks=False, domain=False)),
        y=alt.Y("green:Q", title=None, axis=alt.Axis(format="%", labelColor=TOKENS["muted"], gridColor=TOKENS["grid"],
                                                       tickCount=4, domain=False)),
        color=alt.condition("datum.sel", alt.value(TOKENS["primary"]), alt.value(TOKENS["quiet"])),
        tooltip=[alt.Tooltip("month:N", title="Month"), alt.Tooltip("green:Q", format=".0%", title="Green cropland")])
    lab = bar.mark_text(dy=-8, fontSize=12, color=TOKENS["ink"]).encode(text=alt.Text("green:Q", format=".0%"))
    st.altair_chart((bar + lab).properties(height=240).configure_view(stroke=None),
                    alt="Share of cropland that is green in each month")
    note("Two peaks a year: winter (rabi) crops such as wheat in February–March, summer (kharif) crops such as rice "
         "and cotton in August–October. The dark bar is the month on the map.")
