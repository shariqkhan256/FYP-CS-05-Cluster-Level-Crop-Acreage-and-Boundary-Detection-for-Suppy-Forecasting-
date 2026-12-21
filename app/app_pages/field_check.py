"""Field check: the sample points VGreen staff visit. Points (map, classes, planner), Visit mode for a phone, and
Upload. Every answer is saved to the area's field-check file at once (fieldcheck.py)."""

import tempfile
from pathlib import Path

import altair as alt
import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from common import load_geo, load_table, mtime, require_run, run_files
import croptype_view
import fieldcheck as fc
from viz import (BLUES, TOKENS, UNASSIGNED, answer, empty_state, field_map, fill_by_category, hex_rgb, legend, note,
                 season_image)

from cropacre import units
from cropacre.boundary.area import compare_with_reference
from cropacre.boundary.evaluate import evaluate_boundaries

rd = require_run()
rf = run_files(rd)
strata = rf["strata"]
sheet = fc.load_sheet(rd)
if sheet is None or strata is None:
    empty_state("No field-check sample yet",
                "The field check is a random sample of points, spread over the map's crop classes, that VGreen staff "
                "visit to record the crop actually growing there. It is drawn by the pipeline's `sample` step, after "
                "the crop map:\n\n`python -m cropacre.pipeline --config <config> --stages sample`",
                icon="pin_drop", page="app_pages/areas.py", label="See this area's status")
    st.stop()

areas = pd.Series(strata["areas_m2"])
fields = load_table(str(rd / "fields_crop.gpkg"), mtime(rd / "fields_crop.gpkg"))
done_mask = fc.checked(sheet)
done, n = int(done_mask.sum()), len(sheet)
summ = (croptype_view.load(rd) or (None,))[0]
map_season = croptype_view.default_season(summ) if summ else None
classes = fc.crop_choices(list(areas.index), map_season["classes"] if map_season else None)

answer(f"{done} of {n} points checked" if done < n else f"All {n} points checked",
       [("pin_drop", f"{n} points spread over {len(areas)} map classes"),
        ("eco", f"Drawn on the {map_season['name']} crop map" if map_season else "Drawn on the growth-pattern groups")])
st.progress(done / n if n else 0.0, text=f"{done / n:.0%} of the sample checked" if n else None)

mode = st.segmented_control("Mode", ["Points", "Visit mode", "Upload"], default="Points", key="fc_mode",
                            required=True, label_visibility="collapsed", bind="query-params",
                            help="Points: where to go and why. Visit mode: one point at a time, on a phone, saving "
                                 "as you go. Upload: a sheet filled in offline.")
colors = {fc.stratum_name(s): fc.stratum_color(s) for s in areas.index}

# ============================================================================ points
if mode == "Points":
    with st.container(border=True):
        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.subheader("Where to check", anchor=False)
            f = fields.copy()
            f["stratum_name"] = fc.stratum_key(f).map(fc.stratum_name)
            pts = sheet[["sample_id", "stratum_name", "field_id", "lon", "lat"]].copy()
            pts["field_id"] = pts["field_id"].fillna(-1).astype(int).astype(str).replace("-1", "outside")
            pts["point"] = "#" + pts["sample_id"].astype(str) + np.where(done_mask, " (checked)", "")
            pts["color"] = [hex_rgb(colors.get(s, UNASSIGNED)) for s in pts["stratum_name"]]
            pts["line"] = [[27, 42, 34, 255] if d else [255, 255, 255, 255] for d in done_mask]
            layer = pdk.Layer("ScatterplotLayer", id="points", data=pts, get_position=["lon", "lat"],
                              get_fill_color="color", get_line_color="line", stroked=True, line_width_min_pixels=2,
                              get_radius=22, radius_min_pixels=5, pickable=True)
            field_map(rd, fields=f, fill=fill_by_category(f, "stratum_name", colors, 70),
                      background=season_image(str(rd), mtime(rd / "rgb.png")), extra_layers=[layer], height=470,
                      key="fc_map", tooltip={"Point": "point", "Map class": "stratum_name", "Field": "field_id"},
                      alt="Field-check sample points over the map classes")
            legend(list(colors.items()), title="Map classes")
            note("Each dot is one point to visit, coloured by what the map shows there; checked points have a dark "
                 "ring.")
        with right:
            tbl = pd.DataFrame({"stratum": areas.index, "Map class": [fc.stratum_name(s) for s in areas.index],
                                "Acres": units.m2_to_acres(areas.values), "Share": 100 * areas.values / areas.sum()})
            cnt = sheet.assign(d=done_mask).groupby("stratum").agg(Points=("sample_id", "size"), Checked=("d", "sum"))
            tbl = tbl.merge(cnt.reset_index(), on="stratum", how="left").drop(columns="stratum")
            st.dataframe(tbl, hide_index=True, width="stretch", alt="Map classes, mapped area and sample points",
                         column_config={"Acres": st.column_config.NumberColumn(format="%,.0f"),
                                        "Share": st.column_config.NumberColumn(format="%.0f%%"),
                                        "Checked": st.column_config.NumberColumn("Done", format="%d")})
            st.markdown("**How the check works**  \n"
                        "1. Open **Visit mode** on a phone, or download the sheet from **Export**.  \n"
                        "2. Go to each point and record the crop growing in that field.  \n"
                        "3. Answers are saved as you go; a sheet filled offline goes in through **Upload**.")
            note("Points are random within each map class, so the check measures the map's mistakes without bias. "
                 "'Outside fields' catches crops the boundary step missed.")

    with st.expander("How many points are needed? (precision planner)", icon=":material/tune:"):
        note("Enter the share of each map class you expect to be the target crop. The expected 95 % range of the "
             "target crop's acres follows from Olofsson et al. (2014), eq. 10; nothing is simulated.")
        W = areas / areas.sum()
        plan = pd.DataFrame({"Map class": [fc.stratum_name(s) for s in areas.index], "Expected target share": 0.5})
        plan = st.data_editor(plan, hide_index=True, disabled=["Map class"], key="plan_editor",
                              column_config={"Expected target share": st.column_config.NumberColumn(
                                  min_value=0.0, max_value=1.0, step=0.05, format="%.2f")})
        p = plan["Expected target share"].fillna(0).to_numpy()
        A_ac = units.m2_to_acres(areas.sum())
        rows = []
        for k in range(40, 1001, 20):
            nh = np.maximum(2, np.round(k * W.values))
            se = np.sqrt(np.sum(W.values ** 2 * p * (1 - p) / (nh - 1)))
            rows.append(dict(points=k, ci=1.96 * se * A_ac))
        pl = pd.DataFrame(rows)
        cur = pl.iloc[(pl.points - n).abs().argmin()]
        line = alt.Chart(pl).mark_line(color=BLUES[4], strokeWidth=2).encode(
            x=alt.X("points:Q", title="Total sample points"),
            y=alt.Y("ci:Q", title="Expected ± acres (95 %)", axis=alt.Axis(gridColor=TOKENS["grid"])),
            tooltip=[alt.Tooltip("points:Q", title="Points"), alt.Tooltip("ci:Q", format=",.0f", title="± acres")])
        dot = alt.Chart(pd.DataFrame([cur])).mark_point(filled=True, size=90, color=TOKENS["ink"]).encode(
            x="points:Q", y="ci:Q")
        lab = dot.mark_text(align="left", dx=8, dy=-8, color=TOKENS["ink"]).encode(
            text=alt.value(f"this sample: {n} points"))
        st.altair_chart((line + dot + lab).properties(height=240), alt="Expected 95 % range against sample size")

# ============================================================================ visit mode (phone first)
elif mode == "Visit mode":
    ids = sheet.sample_id.astype(int).tolist()
    open_ids = sheet.sample_id[~done_mask].astype(int).tolist()
    if "fc_point" not in st.session_state or st.session_state.fc_point not in ids:
        st.session_state.fc_point = open_ids[0] if open_ids else ids[0]

    def go(step: int, only_open: bool = False):
        pool = open_ids if only_open and open_ids else ids
        cur_ = st.session_state.fc_point
        later = [i for i in pool if (i > cur_ if step > 0 else i < cur_)]
        st.session_state.fc_point = (later[0] if step > 0 else later[-1]) if later else cur_

    def save(pid: int):
        crop = st.session_state.get(f"fc_crop_{pid}")
        fc.save_answer(rd, pid, crop, st.session_state.get(f"fc_note_{pid}", ""))
        st.session_state.fc_saved = (pid, crop)
        if crop:
            go(+1, only_open=True)

    status = {i: "checked" if d else "to check" for i, d in zip(sheet.sample_id.astype(int), done_mask)}
    st.selectbox("Point", ids, key="fc_point", format_func=lambda i: f"Point {i} ({status[i]})",
                 help="Saving moves on to the next point still to check.")
    if (saved := st.session_state.pop("fc_saved", None)) is not None:
        st.toast(f"Point {saved[0]}: {'saved as ' + saved[1] if saved[1] else 'answer cleared'}",
                 icon=":material/check_circle:")
    pid = st.session_state.fc_point
    r = sheet[sheet.sample_id == pid].iloc[0]
    with st.container(border=True):
        st.subheader(f"Point {pid}", anchor=False)
        with st.container(horizontal=True, gap="small"):
            st.badge(f"Map says: {r.stratum_name}", icon=":material/map:", color="blue")
            st.badge(f"Checked: {r.reference_crop}" if pd.notna(r.reference_crop) else "Not checked yet",
                     icon=":material/check_circle:" if pd.notna(r.reference_crop) else ":material/schedule:",
                     color="green" if pd.notna(r.reference_crop) else "gray")
        where = f"Field {int(r.field_id)}" if pd.notna(r.field_id) else "Outside the mapped fields"
        note(f"{where} · {r.lat:.5f}, {r.lon:.5f}")
        st.link_button("Navigate there in Google Maps", f"https://www.google.com/maps/dir/?api=1&destination="
                       f"{r.lat},{r.lon}", icon=":material/directions:", type="primary", width="stretch")
        dot = pdk.Layer("ScatterplotLayer", id="point", data=pd.DataFrame({"lon": [r.lon], "lat": [r.lat]}),
                        get_position=["lon", "lat"], get_fill_color=hex_rgb(TOKENS["primary"]),
                        get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=3, get_radius=8,
                        radius_min_pixels=8)
        field_map(rd, fields=fields, background=season_image(str(rd), mtime(rd / "rgb.png")), extra_layers=[dot],
                  highlight=int(r.field_id) if pd.notna(r.field_id) else None, height=260, zoom=16.5,
                  center=(float(r.lat), float(r.lon)), key=f"fc_pointmap_{pid}", alt=f"Where point {pid} is")
        with st.form(f"fc_form_{pid}", border=False):
            st.pills("What is growing in this field?", classes, key=f"fc_crop_{pid}",
                     default=r.reference_crop if pd.notna(r.reference_crop) and r.reference_crop in classes else None,
                     help=f"'{classes[-1]}' covers crops not listed (gram, fodder, vegetables, orchard) and bare or "
                          "fallow land; name the crop in the note.")
            st.text_input("Note (optional)", value="" if pd.isna(r.visit_note) else str(r.visit_note),
                          key=f"fc_note_{pid}", placeholder="e.g. gram, recently harvested, mixed field")
            st.form_submit_button("Save and go to the next point", type="primary", icon=":material/check:",
                                  width="stretch", on_click=save, args=(pid,))
    with st.container(horizontal=True):
        st.button("Previous", icon=":material/chevron_left:", on_click=go, args=(-1,), width="stretch")
        st.button("Skip", icon=":material/chevron_right:", on_click=go, args=(+1,), width="stretch",
                  help="Leave this point for later.")
    note("Answers are saved on this computer as soon as you press Save, so a dropped connection loses nothing. "
         "Record what you see, not what the map says: the check measures the map's mistakes.")

# ============================================================================ upload
else:
    with st.container(border=True):
        st.subheader("Upload a filled field sheet", anchor=False)
        note("The sheet from Export → Field-check sheet, with the `reference_crop` column filled in offline. Answers "
             "are matched by `sample_id`; each point's map class always comes from the original sample.")
        up = st.file_uploader("Filled field sheet (CSV)", type=["csv"], key="fc_upload")
        if up is not None:
            df = pd.read_csv(up)
            if not {"sample_id", "reference_crop"} <= set(df.columns):
                st.error("The sheet needs the columns `sample_id` and `reference_crop`, as in the downloaded sheet.",
                         title="Not a field sheet", icon=":material/error:")
            else:
                filled = df[df.reference_crop.notna() & (df.reference_crop.astype(str).str.strip() != "")]
                unknown = sorted(set(filled.reference_crop.astype(str).str.strip()) - set(classes))
                st.markdown(f"**{len(filled)}** of {len(df)} rows have a crop recorded.")
                if unknown:
                    st.warning("These crop names are not on the map's list, so they count as separate classes: "
                               + ", ".join(unknown) + f". Use the map's spelling, or '{classes[-1]}'.",
                               title="Check the spelling", icon=":material/spellcheck:")
                if st.button("Add these answers to the field check", type="primary", icon=":material/upload:"):
                    taken, changed = fc.merge_upload(rd, df)
                    st.success(f"{taken} answers added" + (f"; {changed} earlier answers replaced." if changed else "."),
                               icon=":material/check_circle:")

    with st.container(border=True):
        st.subheader("Check the field boundaries against surveyed plots", anchor=False)
        note("Field outlines that VGreen traced on drone images or walked with GPS (GeoJSON or GeoPackage). Scores "
             "follow the Fields of The World benchmark.")
        ref_up = st.file_uploader("Reference field outlines", type=["geojson", "json", "gpkg"], key="fc_ref")
        if ref_up is not None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / ref_up.name
                p.write_bytes(ref_up.getvalue())
                ref = gpd.read_file(p)
            if ref.crs is None:
                ref = ref.set_crs(4326)
            geo = load_geo(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
            m = evaluate_boundaries(geo, ref)
            with st.grid(5, gap="small"):
                st.metric("Reference fields", m["n_reference"], border=True)
                st.metric("Pixel IoU", f"{m['pixel_iou']:.2f}", border=True)
                st.metric("Object mIoU", f"{m['object_miou']:.2f}", border=True)
                st.metric("Found (IoU ≥ 0.5)", f"{m['detection_rate']:.0%}", border=True)
                st.metric("Mean split", f"{m['mean_split']:.2f}", border=True)
            st.dataframe(compare_with_reference(geo, ref), hide_index=True, alt="Area error per reference plot")
