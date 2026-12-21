import altair as alt
import streamlit as st

from common import crop_bundle, load_table, mtime, require_run, run_files
import croptype_view
from viz import (CROP_COLORS, GREENS, OTHER_COLOR, OTHER_LABEL, STATUS_COLORS, answer, field_map, fill_by_category,
                 fmt_date, legend, note, ramp_legend, ranked_bars, season_image, season_products)

rd = require_run()
rf = run_files(rd)
meta, cfg = rf["meta"], rf["cfg"]
ct = croptype_view.load(rd)
fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
if fields is None:
    st.title("Nothing mapped yet", anchor=False)
    st.info("Run the pipeline's `boundaries` and `crop` stages to fill this page.", title="No fields yet",
            icon=":material/hourglass_empty:")
    st.stop()

aoi = cfg.get("aoi", {})
total_acres = float(fields["acres"].sum())
place = aoi.get("district") or aoi.get("description", rd.name)
demo = not cfg.get("crop", {}).get("target_crop")
facts = [("location_on", f"{place} district, demo area" if demo else place),
         ("grid_on", f"{len(fields):,} fields, {total_acres:,.0f} acres of cropland"),
         ("satellite_alt", f"Newest satellite image {fmt_date(meta['dates'][-1])}")]

# ============================================================================ crop types available
if ct:
    summ, preds = ct
    seasons = {S["name"]: S for S in summ["seasons"]}
    default = next(S["name"] for S in summ["seasons"]
                   if S["key"] == summ.get("map_season", summ["seasons"][-1]["key"]))
    S = seasons[st.session_state.get("ov_season") or default]
    P = croptype_view.with_class(preds[S["key"]], fields)
    by = croptype_view.acres_by_class(P)
    crops = [c for c in by.index if c in CROP_COLORS]
    top = crops[0]
    answer(f"{S['name']}: {top.lower()} leads with {by.acres[top]:,.0f} of {total_acres:,.0f} acres", facts)

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Which crop is where", anchor=False)
            st.segmented_control("Season", list(seasons), default=default, key="ov_season",
                                 label_visibility="collapsed")
            view = st.segmented_control("Map", ["Crops", "Satellite", "Greenness"], default="Crops",
                                        key="ov_view", label_visibility="collapsed") or "Crops"
        left, right = st.columns([3, 2], gap="medium")
        with left:
            bg = season_image(str(rd), mtime(rd / "rgb.png"))
            colors = {**CROP_COLORS, **STATUS_COLORS}
            tip = {"Field": "field_id", "Crop": "class", "Acres": "acres"}
            if view == "Crops":
                field_map(rd, fields=P, fill=fill_by_category(P, "class", colors, alpha=200), background=bg,
                          tooltip=tip, height=500, key=f"ov_map_{S['key']}",
                          alt=f"Fields coloured by crop, {S['name']}")
                legend([(c, colors[c]) for c in by.index])
            elif view == "Greenness":
                with st.spinner("Preparing the year's greenness image (first time only)…"):
                    sp = season_products(str(rd), mtime(rd / "s2_cube.npz"))
                field_map(rd, fields=P, background=sp["peak_ndvi"], tooltip=tip, height=500,
                          key="ov_map_ndvi", outline=(40, 40, 40, 140), alt="Peak greenness of the year")
                ramp_legend(GREENS, 0.05, 0.9, "Peak greenness of the year", low="bare soil", high="dense crop")
            else:
                field_map(rd, fields=P, background=bg, tooltip=tip, height=500, key="ov_map_rgb",
                          alt="Satellite image of the season with field outlines")
                note("Cloud-free Sentinel-2 image of the season; white lines are the field boundaries.")
        with right:
            d = by.reset_index().rename(columns={"class": "crop"})
            d["crop"] = d.crop.where(d.crop.isin(crops), OTHER_LABEL)
            d = d.groupby("crop", as_index=False).agg(acres=("acres", "sum"), fields=("fields", "sum"))
            order = crops + ([OTHER_LABEL] if OTHER_LABEL in set(d.crop) else [])
            d["share"] = d.acres / d.acres.sum()
            st.markdown(f"**Acres by crop, {S['name']}**")
            ranked_bars(d, "crop", "acres", {**CROP_COLORS, OTHER_LABEL: OTHER_COLOR}, order=order,
                        tooltip=[alt.Tooltip("crop:N", title="Crop"),
                                 alt.Tooltip("acres:Q", format=",.0f", title="Acres"),
                                 alt.Tooltip("fields:Q", format=",", title="Fields"),
                                 alt.Tooltip("share:Q", format=".0%", title="Share")],
                        alt_text=f"Acres per crop, {S['name']}")
            note(f"Each field's crop as read from the satellite, added up. '{OTHER_LABEL}' joins the map's "
                 "'Not cropped' (bare or fallow) and 'Unfamiliar crop' (outside the survey, such as gram, fodder "
                 "or orchards).")
            acc = S["model"].get("local") or {}
            if acc:
                st.badge(f"{acc['overall_accuracy']:.0%} right on {acc['n']:,} surveyed {acc['district']} fields",
                         icon=":material/verified:", color="green",
                         help="The model was trained without this district's survey fields, then tested on them.")

    # ------------------------------------------------------------------ crop calendar (real field data)
    cal = croptype_view.crop_calendar(summ, preds, fields)
    if not cal.empty:
        with st.container(border=True):
            st.subheader("When each crop is in the ground", anchor=False)
            st.altair_chart(croptype_view.calendar_chart(cal), alt="Months each crop is green in these fields")
            note("Bars show the months each crop's fields are green (above half their peak greenness) in this "
                 "year's images; the dot marks the greenest month. Harvest follows the end of each bar.")

    # ------------------------------------------------------------------ next step
    sample_n = sum((rf["strata"] or {}).get("allocation", {}).values())
    with st.container(border=True):
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.markdown(f":material/directions_walk: **Next: check {sample_n} points on the ground.** Until VGreen "
                   "staff confirm the crop at these points, the acres above are map counts, not final acreage."
                   if sample_n else ":material/directions_walk: **Next: create the field-check sample.**")
        b.page_link("app_pages/acreage.py", label="Open the field check", icon=":material/arrow_forward:")

# ============================================================================ growth groups only
else:
    bundle = crop_bundle(rd)
    answer(f"{len(fields):,} fields mapped across {total_acres:,.0f} acres", facts)
    st.info("Crop names appear after the pipeline's crop-type step: "
            "`python -m cropacre.pipeline --config <config> --stages croptype sample`. Until then fields are "
            "grouped by growth pattern only.", title="Crop types not run for this season",
            icon=":material/info:")
    if bundle is not None:
        f, series, desc, cal = bundle
        with st.container(border=True):
            st.subheader("Growth-pattern groups", anchor=False)
            left, right = st.columns([3, 2], gap="medium")
            colors = dict(zip(desc["label"], desc["color"]))
            with left:
                field_map(rd, fields=f, fill=fill_by_category(f, "label", colors),
                          background=season_image(str(rd), mtime(rd / "rgb.png")), height=500, key="ov_map_groups",
                          tooltip={"Field": "field_id", "Group": "label", "Pattern": "pattern", "Acres": "acres"},
                          alt="Fields coloured by growth-pattern group")
                legend([(f"{r.label}: {r.pattern}", r.color) for r in desc.itertuples()])
            with right:
                ranked_bars(desc[["label", "acres"]].rename(columns={"label": "group"}), "group", "acres", colors,
                            order=desc["label"].tolist(),
                            tooltip=[alt.Tooltip("group:N", title="Group"),
                                     alt.Tooltip("acres:Q", format=",.0f", title="Acres")],
                            alt_text="Acres per growth-pattern group")
                note("Groups share a growth curve; they are not crop names.")
