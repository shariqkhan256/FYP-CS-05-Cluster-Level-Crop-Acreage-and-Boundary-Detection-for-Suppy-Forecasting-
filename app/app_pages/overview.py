"""Overview: the answer for the chosen area and season, key figures, a crop map preview and the season timeline."""

import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, load_table, mtime, require_run, run_files
import croptype_view
import export
from viz import (CROP_COLORS, OTHER_COLOR, OTHER_LABEL, STATUS_COLORS, answer, crop_timeline, empty_state, field_map,
                 fill_by_category, green_timeline, legend, month_table, note, ranked_bars, season_image,
                 season_products_loading, timeline_domain)
from viz import crop_calendar as group_calendar

rd = require_run()
rf = run_files(rd)
meta, cfg = rf["meta"], rf["cfg"]
fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
if fields is None or meta is None:
    empty_state("This area is still being processed", "Its fields appear here once the pipeline has found the field "
                "boundaries. Follow its progress under Areas.", icon="pending", page="app_pages/areas.py",
                label="Open Areas")
    st.stop()

aoi = cfg.get("aoi", {})
total = float(fields["acres"].sum())
place = aoi.get("district") or aoi.get("description", rd.name)
demo = not cfg.get("crop", {}).get("target_crop")
year = int(meta["start"][:4])
latest = pd.Timestamp(meta["dates"][-1])
done, n_points = export.check_progress(rd)
cur = croptype_view.current(rd)
bg = season_image(str(rd), mtime(rd / "rgb.png"))

# ============================================================================ answer + key figures
if cur:
    summ, preds, S = cur
    P = croptype_view.with_class(preds[S["key"]], fields)
    by = croptype_view.acres_by_class(P)
    crops = [c for c in by.index if c in CROP_COLORS]
    top = crops[0]
    answer(f"{S['name']}: {top.lower()} leads with {by.acres[top]:,.0f} of {total:,.0f} acres",
           [("location_on", f"{place} district, demo area" if demo else place)])
    local = S["model"].get("local") or {}
else:
    bundle = crop_bundle(rd)
    answer(f"{len(fields):,} fields mapped across {total:,.0f} acres",
           [("location_on", f"{place} district, demo area" if demo else place)])

with st.grid(4, gap="small"):
    st.metric("Cropland", f"{total:,.0f} acres", border=True, height="stretch",
              help="Area inside the mapped field boundaries, measured on the curved Earth.")
    st.metric("Fields", f"{len(fields):,}", border=True, height="stretch",
              help=f"Half of the fields are smaller than {fields.acres.median():.1f} acres.")
    if cur:
        st.metric(f"{top} share", f"{by.acres[top] / total:.0%}", border=True, height="stretch",
                  help=f"{len(crops)} crops found this season. Map count, before the field check.")
    else:
        st.metric("Growth groups", f"{len(bundle[2]) if bundle else 0}", border=True, height="stretch",
                  help="Fields grouped by the shape of their growth curve; crop names need the crop-type step.")
    st.metric("Field check", f"{done} of {n_points} points" if n_points else "Not started", border=True,
              height="stretch", help="Points VGreen staff have checked on the ground. Acres are map counts until "
                                     "the check is complete.")

# ============================================================================ map preview + acres
with st.container(border=True):
    left, right = st.columns([3, 2], gap="medium")
    if cur:
        colors = {**CROP_COLORS, **STATUS_COLORS}
        with left:
            st.subheader("Which crop is where", anchor=False)
            field_map(rd, fields=P, fill=fill_by_category(P, "class", colors, alpha=200), background=bg,
                      tooltip={"Field": "field_id", "Crop": "class", "Acres": "acres"}, height=420,
                      key=f"ov_map_{S['key']}", alt=f"Fields coloured by crop, {S['name']}")
            legend([(c, colors[c]) for c in by.index])
            st.page_link("app_pages/map.py", label="Open the full map: layers, filters and field details",
                         icon=":material/map:")
        with right:
            d = by.reset_index().rename(columns={"class": "crop"})
            d["crop"] = d.crop.where(d.crop.isin(crops), OTHER_LABEL)
            d = d.groupby("crop", as_index=False).agg(acres=("acres", "sum"), fields=("fields", "sum"))
            d["share"] = d.acres / d.acres.sum()
            st.subheader("Acres by crop", anchor=False)
            ranked_bars(d, "crop", "acres", {**CROP_COLORS, OTHER_LABEL: OTHER_COLOR},
                        order=crops + ([OTHER_LABEL] if OTHER_LABEL in set(d.crop) else []),
                        tooltip=[alt.Tooltip("crop:N", title="Crop"),
                                 alt.Tooltip("acres:Q", format=",.0f", title="Acres"),
                                 alt.Tooltip("fields:Q", format=",", title="Fields"),
                                 alt.Tooltip("share:Q", format=".0%", title="Share")],
                        alt_text=f"Acres per crop, {S['name']}")
            note(f"Map counts: each field's crop as read from the satellite, added up. '{OTHER_LABEL}' joins bare or "
                 "fallow fields and crops outside the survey (gram, fodder, orchards).")
            if local:
                st.badge(f"{local['overall_accuracy']:.0%} right on {local['n']:,} surveyed {local['district']} fields",
                         icon=":material/verified:", color="green",
                         help="The model was trained without this district's survey fields, then tested on them.")
            st.page_link("app_pages/acreage.py", label="Acreage & supply", icon=":material/monitoring:")
    else:
        with left:
            st.subheader("Growth-pattern groups", anchor=False)
            if bundle is not None:
                f, series, desc, _ = bundle
                gcol = dict(zip(desc["label"], desc["color"]))
                field_map(rd, fields=f, fill=fill_by_category(f, "label", gcol), background=bg, height=420,
                          key="ov_map_groups", alt="Fields coloured by growth-pattern group",
                          tooltip={"Field": "field_id", "Group": "label", "Pattern": "pattern", "Acres": "acres"})
                legend([(f"{r.label}: {r.pattern}", r.color) for r in desc.itertuples()])
        with right:
            empty_state("Crop names not identified yet",
                        "Fields are grouped by the shape of their growth curve, which separates single from double "
                        "cropping and early from late sowing, but doesn't name crops. Crop names come from the "
                        "pipeline's crop-type step:\n\n`python -m cropacre.pipeline --config <config> --stages "
                        "croptype sample`", icon="eco", border=False)

# ============================================================================ next step
with st.container(border=True, horizontal=True, vertical_alignment="center"):
    if not n_points:
        st.markdown(":material/directions_walk: **Next: draw the field-check sample.** It needs the pipeline's "
                    "`sample` step.")
    elif done < n_points:
        st.markdown(f":material/directions_walk: **Next: check {n_points - done} more points on the ground.** Until "
                    "VGreen staff confirm the crop at these points, the acres above are map counts, not final acreage.")
    else:
        st.markdown(":material/task_alt: **All sample points checked.** Corrected acres and the supply forecast are "
                    "ready.")
    st.page_link("app_pages/field_check.py" if done < n_points or not n_points else "app_pages/acreage.py",
                 label="Open the field check" if done < n_points or not n_points else "Open acreage",
                 icon=":material/arrow_forward:")

# ============================================================================ season timeline (slow first time: last)
with st.container(border=True):
    st.subheader("Season timeline", anchor=False)
    if cur:
        cal = croptype_view.crop_calendar(summ, preds, fields)
        tl_colors, label_col = CROP_COLORS, "crop"
    elif bundle is not None:
        cal = group_calendar(bundle[0], bundle[1], bundle[2])
        tl_colors, label_col = dict(zip(bundle[2]["label"], bundle[2]["color"])), "label"
    else:
        cal = pd.DataFrame()
    domain = timeline_domain(year, cal if len(cal) else None)
    if (rd / "s2_cube.npz").exists():
        sp = season_products_loading(rd)
        st.altair_chart(green_timeline(month_table(sp, year), domain, latest),
                        alt="Share of cropland that is green in each month")
    if len(cal):
        st.altair_chart(crop_timeline(cal, tl_colors, domain, latest, label_col=label_col),
                        alt="Months each crop is green in these fields")
    note("Top: share of cropland that is green each month in this year's cloud-free images. Below: when each "
         + ("crop" if cur else "group") + "'s fields are green (bar) and greenest (dot); harvest follows the end of "
         "each bar. The dashed line is the newest satellite image.")
