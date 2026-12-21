"""Map: every field on one map, with layer toggles, a crop filter and a field inspector beside it.

Replaces the former Fields, Crops and Season pages (docs/design/PRODUCT_RESEARCH_2026.md §3): one map with
layers, as in OneSoil and EOSDA Crop Monitoring, instead of one page per layer.
"""

import altair as alt
import pandas as pd
import streamlit as st

from common import crop_bundle, field_centroids, load_table, mtime, require_run, run_files
import croptype_view
from viz import (BLUES, CROP_COLORS, GREENS, MONTHS, STATUS_COLORS, TOKENS, UNASSIGNED, empty_state, field_map,
                 fill_by_category, fill_by_value, legend, note, ramp_legend, season_image,
                 season_products_loading, selected_field)

rd = require_run()
rf = run_files(rd)
fields = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
if fields is None:
    empty_state("No fields mapped yet", "The map fills in once the pipeline has found this area's field boundaries. "
                "Follow its progress under Areas.", icon="pending", page="app_pages/areas.py", label="Open Areas")
    st.stop()
year = int(rf["meta"]["start"][:4])
cur = croptype_view.current(rd)
bundle = crop_bundle(rd)

F = fields.copy()
F["marla"] = F["acres"] * 160
if cur:
    summ, preds, S = cur
    P = croptype_view.with_class(preds[S["key"]], fields)
    F = F.merge(P.drop(columns=["acres", "kanal"]), on="field_id", how="left")
    F["class"] = F["class"].fillna("Not classified")
    F["conf"] = (F.confidence * 100).round(0).astype("Int64").astype(str).str.replace("<NA>", "–") + " %"
    F["alts"] = F["set"].fillna("").str.replace("|", ", ")
if bundle is not None:
    F = F.merge(bundle[0][["field_id", "label", "pattern"]], on="field_id", how="left")
colors = {**CROP_COLORS, **STATUS_COLORS, "Not classified": UNASSIGNED}

# ------------------------------------------------------------------ controls
layers = (["Crops", "How sure"] if cur else []) + (["Growth groups"] if bundle is not None else []) + \
         ["Field size", "Greenness", "Satellite"]
with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    layer = st.segmented_control("Layer", layers, default=layers[0], key="map_layer", required=True,
                                 bind="query-params",
                                 help="Crops: the crop on each field this season. How sure: the model's confidence. "
                                      "Growth groups: fields with the same growth curve. Greenness and Satellite: "
                                      "the images behind the map, by month.")
    month = None
    if layer in ("Greenness", "Satellite"):
        sp = season_products_loading(rd, height=60)
        months = [m for m in sp["months"] if m["n_dates"]]
        names = ["Whole year"] + [f"{MONTHS[m['month'] - 1]} {year}" for m in months]
        pick = st.select_slider("Image", names, key="map_month", width=560,
                                help="One month's cloud-free images, or the whole year (peak greenness, or the "
                                     "season's true-colour composite).")
        month = None if pick == "Whole year" else months[names.index(pick) - 1]

shown = None
if cur and layer in ("Crops", "How sure"):
    present = [c for c in croptype_view.acres_by_class(F[F["class"] != "Not classified"]).index]
    shown = st.pills("Show crops", present, selection_mode="multi", default=present, key=f"map_crops_{S['key']}",
                     help="Fields of the crops you leave out are drawn as outlines only.")
    shown = shown or []
    sel = F[F["class"].isin(shown)]
    note(f"Showing {len(sel):,} of {len(F):,} fields, {sel.acres.sum():,.0f} of {F.acres.sum():,.0f} acres "
         f"({S['name']}).")

# ------------------------------------------------------------------ the map
map_key = f"map_{layer}_{S['key'] if cur else ''}"
picked = selected_field(st.session_state.get(map_key))
if picked is not None and picked != st.session_state.get("map_last_pick"):
    st.session_state.map_last_pick = picked
    st.session_state.map_field = picked

bg = season_image(str(rd), mtime(rd / "rgb.png"))
tip = {"Field": "field_id", "Acres": "acres"}
outline = (255, 255, 255, 210)
if layer == "Crops":
    fill = fill_by_category(F[F["class"].isin(shown)], "class", colors, alpha=200)
    tip = {"Field": "field_id", "Crop": "class", "How sure": "conf", "Acres": "acres"}
    legend_fn = lambda: legend([(c, colors[c]) for c in shown])  # noqa: E731
elif layer == "How sure":
    fill = fill_by_value(F[F["class"].isin(shown)].fillna({"confidence": 0}), "confidence", 0.3, 1.0, BLUES)
    tip = {"Field": "field_id", "Crop": "class", "How sure": "conf", "Could also be": "alts", "Acres": "acres"}
    legend_fn = lambda: ramp_legend(BLUES, 0.3, 1.0, "How sure the model is", "{:.0%}")  # noqa: E731
elif layer == "Growth groups":
    desc = bundle[2]
    gcol = dict(zip(desc["label"], desc["color"]))
    fill = fill_by_category(F, "label", gcol)
    tip = {"Field": "field_id", "Group": "label", "Pattern": "pattern", "Acres": "acres"}
    legend_fn = lambda: legend([(f"{r.label}: {r.pattern}", r.color) for r in desc.itertuples()])  # noqa: E731
elif layer == "Field size":
    vmax = float(F.acres.quantile(0.95))
    fill = fill_by_value(F, "acres", 0, vmax, BLUES)
    legend_fn = lambda: ramp_legend(BLUES, 0, vmax, "Field size", fmt="{:.0f} ac")  # noqa: E731
elif layer == "Greenness":
    fill, outline = None, (30, 30, 30, 110)
    bg = month["ndvi"] if month else sp["peak_ndvi"]
    legend_fn = lambda: ramp_legend(GREENS, 0.05, 0.9, "Greenness" if month else "Peak greenness of the year",  # noqa: E731
                                    low="bare soil", high="dense crop")
else:
    fill = None
    bg = month["rgb"] if month else bg
    legend_fn = lambda: note("Cloud-free Sentinel-2 image" + (f", median of {month['n_dates']} images"  # noqa: E731
                                                                 if month else " of the season")
                             + "; white lines are the field boundaries.")
left, right = st.columns([5, 2], gap="medium")
with left, st.container(border=True):
    field_map(rd, fields=F, fill=fill, background=bg, tooltip=tip, outline=outline, height=560, key=map_key,
              selectable=True, highlight=st.session_state.get("map_field"),
              alt=f"Field map, {layer.lower()} layer")
    legend_fn()

# ------------------------------------------------------------------ side panel: a field, or the layer's summary
with right:
    fid = st.selectbox("Field", sorted(F.field_id.astype(int).tolist()), index=None, key="map_field",
                       placeholder="Click a field, or type its number",
                       help="Hover the map to see a field's number.")
    if fid is not None:
        f = F[F.field_id == fid].iloc[0]
        with st.container(border=True):
            if cur and isinstance(f.get("status"), str):
                croptype_view.inspector(f, S, croptype_view.month_names(S["months"]), colors)
            else:
                st.subheader(f"Field {fid}", anchor=False)
            if isinstance(f.get("label"), str):
                st.badge(f"{f['label']}: {f['pattern']}", icon=":material/timeline:", color="gray",
                         help="Its growth-pattern group (fields with the same greenness curve through the year).")
            st.table(pd.DataFrame({"Area": ["Acres", "Kanal", "Marla", "Hectares"],
                                   "Value": [f"{f.acres:.2f}", f"{f.kanal:.1f}", f"{f.marla:.0f}",
                                             f"{f.hectares:.3f}"]}), hide_index=True, alt=f"Area of field {fid}")
            c = field_centroids(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
            ll = c[c.field_id == fid].iloc[0]
            st.link_button("Open in Google Maps", f"https://maps.google.com/?q={ll.lat},{ll.lon}",
                           icon=":material/directions:", width="stretch")
    elif layer == "Crops":
        d = F[F["class"].isin(shown)].groupby("class").agg(acres=("acres", "sum"), fields=("field_id", "size"))
        d = d.reindex([c for c in shown if c in d.index]).reset_index()
        d["share"] = 100 * d.acres / F.acres.sum()
        st.dataframe(d, hide_index=True, width="stretch", alt="Acres and fields per crop shown on the map",
                     column_config={"class": "Crop", "acres": st.column_config.NumberColumn("Acres", format="%,.0f"),
                                    "fields": st.column_config.NumberColumn("Fields", format="%,d"),
                                    "share": st.column_config.NumberColumn("Share", format="%.0f%%")})
        note("Map counts for the crops shown. Click a field for how sure the model is and what else it could be.")
    elif layer == "How sure":
        c = F[F["class"].isin(shown)].confidence.dropna()
        st.metric("Fields the model is sure about", f"{(c >= 0.9).mean():.0%}", border=True,
                  help="Share of the shown fields whose crop has a probability of 90 % or more.")
        st.metric("Fields to check first", f"{(c < 0.6).sum():,}", border=True,
                  help="Fields below 60 %: the darker the field, the surer the model. Pale fields are worth a visit.")
        note("Pale fields are where the model hesitates between crops; its 'could also be' list holds the right "
             "crop 9 times in 10 in districts it never saw.")
    elif layer == "Growth groups":
        for r in bundle[2].itertuples():
            note(f"**{r.label}**: {r.pattern}. Greenest in {r.peak_month}; {r.fields:,} fields, median "
                 f"{r.median_acres:.2f} acres.")
    elif layer == "Field size":
        med = F.acres.median()
        h = alt.Chart(F).mark_bar(color=BLUES[4], cornerRadiusEnd=3).encode(
            x=alt.X("acres:Q", bin=alt.Bin(step=0.25, extent=[0, 6]), title="Field size (acres)",
                    axis=alt.Axis(labelColor=TOKENS["muted"], titleColor=TOKENS["muted"])),
            y=alt.Y("count():Q", title="Fields", axis=alt.Axis(labelColor=TOKENS["muted"], titleColor=TOKENS["muted"],
                                                                gridColor=TOKENS["grid"], tickCount=4)),
            tooltip=[alt.Tooltip("acres:Q", bin=alt.Bin(step=0.25, extent=[0, 6]), title="Acres"),
                     alt.Tooltip("count():Q", title="Fields")])
        rule = alt.Chart(pd.DataFrame({"m": [med]})).mark_rule(color=TOKENS["ink"], strokeWidth=1.5,
                                                               strokeDash=[4, 3]).encode(x="m:Q")
        st.altair_chart((h + rule).properties(height=220).configure_view(stroke=None),
                        alt="Histogram of field sizes in acres")
        note(f"Dashed line: the middle field, {med:.2f} acres ({F.kanal.median():.1f} kanal). "
             f"{(F.acres > 6).sum()} fields above 6 acres are not shown.")
    elif month is not None:
        st.metric("Green cropland", f"{month['green_share']:.0%}", border=True,
                  help="Share of cropland with greenness (NDVI) above 0.5: an actively growing crop canopy.")
        st.metric("Average greenness", f"{month['ndvi_mean']:.2f}", border=True,
                  help="Mean NDVI of all cropland: about 0.1 for bare soil, 0.8 or more for a dense crop.")
        note(f"{month['n_dates']} cloud-free image{'s' if month['n_dates'] != 1 else ''}: "
             + ", ".join(pd.Timestamp(d).strftime("%d %b") for d in month["dates"]) + ".")
    else:
        note("Pick a month above to see that month's images and how much of the cropland was green.")
