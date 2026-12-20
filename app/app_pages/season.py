import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, mtime, require_run, run_files
from viz import GREENS, MONTHS, field_map, fill_by_category, legend, profile_chart, ramp_legend, season_products

rd = require_run()
rf = run_files(rd)
if not (rd / "s2_cube.npz").exists():
    st.info("The satellite cube is missing; run the `ingest` stage.", title="No imagery")
    st.stop()
sp = season_products(str(rd), mtime(rd / "s2_cube.npz"))
bundle = crop_bundle(rd)

st.title("Season timelapse", anchor=False)
st.caption("Monthly cloud-free Sentinel-2 composites (median of the clear dates in each month). Step through the "
           "year to see sowing, green-up, harvest and the switch from rabi (winter) to kharif (summer) crops.")

months = [m for m in sp["months"] if m["n_dates"]]
names = [MONTHS[m["month"] - 1] for m in months]
by_name = dict(zip(names, months))

with st.container(horizontal=True, vertical_alignment="bottom"):
    pick = st.select_slider("Month", names, value="Mar" if "Mar" in names else names[0], key="season_month")
    view = st.segmented_control("Show", ["True colour", "Greenness (NDVI)", "Crop groups"],
                                default="Greenness (NDVI)", key="season_view")
view = view or "Greenness (NDVI)"
m = by_name[pick]
prev = months[names.index(pick) - 1] if names.index(pick) > 0 else None

left, right = st.columns([3, 1], gap="medium")
with left, st.container(border=True):
    fields = desc = None
    if bundle is not None:
        fields, series, desc, cal = bundle
    if view == "Crop groups" and desc is not None:
        field_map(rd, fields=fields, fill=fill_by_category(fields, "label", dict(zip(desc.label, desc.color)), 140),
                  background=m["rgb"], height=560, key="season_map_groups",
                  tooltip={"Field": "field_id", "Group": "label", "Pattern": "pattern", "Acres": "acres"},
                  alt=f"Crop groups over the {pick} true-colour composite")
        legend([(f"{r.label} · {r.pattern}", r.color) for r in desc.itertuples()])
    else:
        bg = m["ndvi"] if view.startswith("Greenness") else m["rgb"]
        field_map(rd, fields=fields, background=bg, height=560, key="season_map",
                  outline=(30, 30, 30, 90) if view.startswith("Greenness") else (255, 255, 255, 120),
                  tooltip={"Field": "field_id", "Acres": "acres", "Group": "label", "Peak": "NDVI_peak_date"}
                  if fields is not None and "label" in fields else None,
                  alt=f"{view} composite for {pick}")
        if view.startswith("Greenness"):
            ramp_legend(GREENS, 0.05, 0.9, "NDVI: bare soil → dense green crop")
    st.caption(f"{pick}: {m['n_dates']} clear date(s): {', '.join(m['dates'])}")

with right:
    share = m["green_share"]
    d_share = None if prev is None else f"{100 * (share - prev['green_share']):+.0f} pts"
    st.metric("Green cropland", f"{share:.0%}", d_share, border=True, delta_description="vs previous month",
              help="Share of cropland pixels with NDVI > 0.5 (actively growing crop canopy).")
    nd_prev = None if prev is None else round(m["ndvi_mean"] - prev["ndvi_mean"], 2)
    st.metric("Mean cropland NDVI", f"{m['ndvi_mean']:.2f}", nd_prev, border=True,
              delta_description="vs previous month")
    if bundle is not None and not cal.empty:
        mid = pd.Timestamp(f"{rf['meta']['start'][:4]}-{months[names.index(pick)]['month']:02d}-15")
        active = cal[(cal.start <= mid) & (cal.end >= mid)]
        with st.container(border=True):
            st.markdown("**Growing this month**")
            if active.empty:
                st.caption("No group is in its main growing window: mostly bare or harvested fields.")
            for r in active.itertuples():
                stage = "before peak (vegetative)" if mid < r.peak else "after peak (ripening / harvest)"
                st.markdown(f":material/eco: **{r.label}** ({r.season}) · {stage}")

with st.container(border=True):
    st.subheader("Through the year", anchor=False)
    c1, c2 = st.columns(2, gap="medium")
    ms = pd.DataFrame([dict(month=MONTHS[x["month"] - 1], order=x["month"], green=x["green_share"],
                            sel=MONTHS[x["month"] - 1] == pick) for x in months])
    bar = alt.Chart(ms).mark_bar(cornerRadiusEnd=4, width=22).encode(
        x=alt.X("month:N", sort=alt.SortField("order"), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("green:Q", title="Green cropland share", axis=alt.Axis(format="%", gridOpacity=0.4)),
        color=alt.condition("datum.sel", alt.value("#15803D"), alt.value("#a7c4ad")),
        tooltip=[alt.Tooltip("month:N", title="Month"), alt.Tooltip("green:Q", format=".0%", title="Green share")])
    c1.altair_chart(bar.properties(height=260), alt="Share of cropland that is green in each month")
    if bundle is not None:
        c2.altair_chart(profile_chart(fields, series, desc, height=260,
                                      highlight_month=months[names.index(pick)]["month"]),
                        alt="Mean NDVI per crop group with the selected month highlighted")
