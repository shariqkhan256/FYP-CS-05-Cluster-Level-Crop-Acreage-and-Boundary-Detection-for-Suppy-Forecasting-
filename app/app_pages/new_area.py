"""New area: pick a place and a year, then run the whole pipeline for it in the background."""

import datetime as dt
import math
import re
import time
from pathlib import Path

import folium
import pandas as pd
import requests
import streamlit as st
import yaml
from folium.plugins import Draw
from streamlit_folium import st_folium

import jobs
from common import ROOT, RUNS, run_label
from cropacre.crop.croptype import SEASONS, season_name, season_window
from viz import PRIMITIVE, answer, fmt_date, note

MAX_KM = 6            # longest side allowed: larger areas can run out of memory in the crop-type step
MIN_KM = 0.5          # shortest side: about 50 Sentinel-2 pixels; smaller boxes hold too few fields to group and sample
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/"
DEMO_CENTRE = (32.659, 71.511)               # the Mianwali demo area
PAKISTAN = dict(lat=(23.5, 37.2), lon=(60.8, 77.9))
ACRES_PER_KM2 = 247.105
NOT_LISTED = "Not in the list"


# ----------------------------------------------------------------------------- helpers
@st.cache_data(ttl="1d", show_spinner="Looking up the place…")
def search_places(query: str) -> list[dict] | None:
    """Places in Pakistan matching `query`, from OpenStreetMap's Nominatim; None if the search failed.
    Only the typed place name is sent. Results are cached, as Nominatim's usage policy asks."""
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", timeout=15,
                         params={"q": query, "format": "json", "countrycodes": "pk", "limit": 8, "accept-language": "en"},
                         headers={"User-Agent": "CropAcre-dashboard/1.0"})
        r.raise_for_status()
    except requests.RequestException:
        return None
    out = []
    for hit in r.json():
        parts = [x.strip() for x in hit["display_name"].split(",")]
        parts = [x for x in parts if x != "Pakistan" and not x.isdigit() and not x.endswith(" Division")]
        label = ", ".join(parts)
        if label not in {o["label"] for o in out}:
            out.append(dict(label=label, lat=float(hit["lat"]), lon=float(hit["lon"])))
    return out


def plain(text: str) -> str:
    """Log text shown inside markdown: no link brackets, LaTeX or code marks."""
    return text.replace("[", "(").replace("]", ")").replace("$", "\\$").replace("`", "'")


def parse_point(text: str):
    """'32.659, 71.511' or a Google Maps link -> ((lat, lon), None) or (None, problem)."""
    t = (text or "").strip()
    if not t:
        return None, None
    if "goo.gl" in t or "maps.app" in t:
        return None, ("Short share links can't be read. In Google Maps, right-click the spot and click the "
                      "numbers at the top of the menu to copy them, then paste them here.")
    m = re.search(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)", t) or re.search(r"(-?\d{1,2}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)", t)
    if not m:
        return None, "Enter latitude and longitude in decimal degrees, for example 32.659, 71.511."
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, "Those numbers are not a place on Earth. Latitude comes first, then longitude."
    return (lat, lon), None


def box_from_point(lat: float, lon: float, km: float) -> list[float]:
    half = km / 2
    dlat, dlon = half / 110.574, half / (111.320 * math.cos(math.radians(lat)))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]


def box_size_km(b: list[float]) -> tuple[float, float]:
    mid = math.radians((b[1] + b[3]) / 2)
    return (b[2] - b[0]) * 111.320 * math.cos(mid), (b[3] - b[1]) * 110.574


def base_map(centre, zoom: int) -> folium.Map:
    """Satellite photo with place names and roads on top, and a street map to switch to."""
    m = folium.Map(location=centre, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(ESRI + "World_Imagery/MapServer/tile/{z}/{y}/{x}", name="Satellite",
                     attr="Imagery © Esri and its data providers").add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map", show=False).add_to(m)
    folium.TileLayer(ESRI + "Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}", name="Roads",
                     attr="Esri", overlay=True).add_to(m)
    folium.TileLayer(ESRI + "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", name="Place names",
                     attr="Esri", overlay=True).add_to(m)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    return m


def draw_box(m: folium.Map, b: list[float]) -> None:
    bounds = [[b[1], b[0]], [b[3], b[2]]]
    folium.Rectangle(bounds, color=PRIMITIVE["loam-900"], weight=6, fill=False).add_to(m)
    folium.Rectangle(bounds, color="#FFFFFF", weight=3, fill=False, tooltip="Area to process").add_to(m)


def season_end(year: int) -> dt.date:
    return min(dt.date(year, 12, 31), dt.date.today() - dt.timedelta(days=1))


def crop_seasons(year: int, end: dt.date) -> list[str]:
    """Survey seasons that are complete inside the run (same rule as cropacre.pipeline.croptype_seasons)."""
    today = dt.date.today().isoformat()
    return [season_name(s, year) for s in SEASONS
            if season_window(s, year)[1] <= end.isoformat() and season_window(s, year)[1] < today]


def slug(name: str, year: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s if s.endswith(str(year)) else f"{s}_{year}"


@st.cache_data(show_spinner=False)
def survey_districts() -> list[str]:
    d = ROOT / "data_cache" / "pk_crop_sits"
    names: set[str] = set()
    for season in SEASONS:
        p = d / f"meta_{season}.csv"
        if p.exists():
            names |= set(pd.read_csv(p, usecols=["District"]).District.astype(str))
    return sorted(names)


def write_config(name: str, label: str, bbox: list[float], year: int, end: dt.date,
                 district: str | None) -> Path:
    cfg = {
        "aoi": {"name": name, "bbox": [round(v, 5) for v in bbox], "description": f"{label} (added from the dashboard)",
                "district": district},
        "season": {"start": f"{year}-01-01", "end": end.isoformat(), "max_scene_cloud": 60,
                   "min_clear_fraction": 0.85, "resolution": 10, "min_days_between": 8},
        "boundary": {"method": "watershed", "upsample": 2, "use_ftw": True, "ftw_year": min(year, 2025),
                     "ftw_weight": 0.3},
        "crop": {"target_crop": None, "labels_path": None, "label_column": "crop", "use_aef": True,
                 "aef_year": year, "regular_step_days": 10, "croptype": True},
        "supply": {"crop_name": None, "days_emergence_to_harvest_min": None, "days_emergence_to_harvest_max": None,
                   "yield_per_acre_low": None, "yield_per_acre_high": None, "yield_unit": "maund"},
        "output_dir": "runs",
    }
    path = jobs.CONFIGS / f"{name}.yaml"
    header = (f"# {label}: created from the dashboard's New area page on {dt.date.today().isoformat()}.\n"
              "# Same settings as configs/demo_mianwali_2026.yaml; supply values still come from VGreen.\n")
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def launch(label: str, bbox: list[float], year: int, end: dt.date, district: str | None) -> None:
    """Button callback: write the config, start the run, and clear the form for the next area."""
    name = slug(label, year)
    try:
        jobs.start(write_config(name, label, bbox, year, end, district), name)
    except RuntimeError as e:
        st.session_state.na_error = str(e)
        return
    st.session_state.na_name = ""
    st.session_state.na_point = ""


def stage_badges(rd, job) -> None:
    look = {"done": (":material/check_circle:", "green"), "running": (":material/progress_activity:", "orange"),
            "waiting": (":material/schedule:", "gray"), "failed": (":material/error:", "red")}
    with st.container(horizontal=True, gap="small"):
        for i, (name, status) in enumerate(jobs.stage_progress(rd, job), 1):
            icon, color = look[status]
            st.badge(f"{i}. {name}", icon=icon, color=color)


def show_log(rd, expanded=False) -> None:
    with st.expander("Pipeline log", icon=":material/terminal:", expanded=expanded):
        st.code("\n".join(jobs.log_tail(rd, 25)) or "(empty)", language=None, wrap_lines=True)


# ----------------------------------------------------------------------------- run status
@st.fragment(run_every="3s")
def progress_card(rd) -> None:
    job = jobs.refresh(rd)
    if not job or job.get("state") != "running":
        st.rerun()
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f"Processing {run_label(rd.name)}", anchor=False)
            if st.button("Stop this run", icon=":material/stop_circle:", key="na_stop"):
                jobs.stop(rd)
                st.rerun()
        stage_badges(rd, job)
        tail = jobs.log_tail(rd, 1)
        latest = re.sub(r"^\[\d\d:\d\d:\d\d\]\s*", "", tail[-1]) if tail else "starting"
        note(f":material/timer: Running for {(time.time() - job['started']) / 60:.0f} min. "
             f"Latest step: {plain(latest[:160])}")
        show_log(rd)


def result_card(rd, job) -> None:
    label = run_label(rd.name)
    state = job.get("state")
    with st.container(border=True):
        if state == "done":
            st.subheader(f"{label} is ready", anchor=False)
            stage_badges(rd, job)
            note(f"Finished after {(job['finished'] - job['started']) / 60:.0f} min. It is now in the "
                 "area picker on the left.")
        else:
            stopped = state == "stopped"
            st.subheader(f"{label} was stopped" if stopped else f"{label} did not finish", anchor=False)
            stage_badges(rd, job)
            if stopped:
                note("Stopped from this page.")
            elif (kind := jobs.failure_kind(rd)) == "network":
                note("Satellite data stopped downloading part-way (a network timeout or a cut-off transfer). This is "
                     "usually temporary: run it again later. Images already downloaded are reused.")
            elif kind == "silent":
                note("The run stopped without an error message. That usually means the computer ran out of "
                     f"memory ({jobs.free_memory_gb():.1f} GB free now). Close other programs, such as browsers and "
                     "other dashboards, then run it again.")
            else:
                note("The pipeline hit an error; the log below shows where. Running it again redoes every step.")
            show_log(rd, expanded=not stopped)
        with st.container(horizontal=True, gap="small"):
            if state == "done":
                if st.button("Open it", type="primary", icon=":material/arrow_forward:", key="na_open",
                             on_click=lambda: st.session_state.update(run=rd.name)):
                    jobs.dismiss(rd)
                    st.switch_page("app_pages/overview.py")
            else:
                if st.button("Run again", type="primary", icon=":material/replay:", key="na_retry"):
                    jobs.start(ROOT / job["config"], rd.name)
                    st.rerun()
            if st.button("Dismiss", key="na_dismiss"):
                jobs.dismiss(rd)
                st.rerun()


# ----------------------------------------------------------------------------- page
st.page_link("app_pages/areas.py", label="All areas", icon=":material/arrow_back:")
answer("Map a new area", [("travel_explore", "Pick a place and a year; CropAcre runs every step on its own"),
                          ("hourglass_top", "One area at a time; it joins the area picker when it is ready")])

running = jobs.active()
if running:
    progress_card(running[0])
elif (last := jobs.latest()) is not None:
    result_card(*last)

bbox, problems = None, []
with st.container(border=True):
    st.subheader("Where", anchor=False)
    place = None
    f1, f2 = st.columns([2, 3], vertical_alignment="bottom")
    query = f1.text_input("Find a place", key="na_find", placeholder="Village, town or city, e.g. Kalabagh",
                          help="Searches OpenStreetMap for places in Pakistan. Pick the right one from the list.")
    if query.strip():
        hits = search_places(query.strip())
        if hits is None:
            f2.warning("The place search is not responding. Try again, or enter a point below.",
                       icon=":material/wifi_off:")
        elif not hits:
            f2.warning(f"No place called “{plain(query.strip())}” found in Pakistan. Check the spelling, or try "
                       "the nearest town.", icon=":material/search_off:")
        else:
            pick = f2.selectbox(f"{len(hits)} match{'es' if len(hits) > 1 else ''}", range(len(hits)), key="na_match",
                                format_func=lambda i: hits[i]["label"])
            place = (hits[pick]["lat"], hits[pick]["lon"])
    how = st.segmented_control("Choose the area by", ["Point and size", "Draw on a map"], default="Point and size",
                               key="na_how") or "Point and size"
    if how == "Point and size":
        if place and place != st.session_state.get("na_place_seen"):
            st.session_state.na_place_seen = place          # a newly chosen place becomes the centre point
            st.session_state.na_point_clicked = f"{place[0]:.5f}, {place[1]:.5f}"
        if (clicked := st.session_state.pop("na_point_clicked", None)) is not None:
            st.session_state.na_point = clicked   # set before the text box is drawn
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        text = c1.text_input("Centre point", key="na_point", placeholder="32.659, 71.511 or a Google Maps link",
                             help="Click the map below, or type latitude then longitude in decimal degrees. In Google "
                                  "Maps, right-click a spot and click the numbers at the top of the menu to copy them.")
        km = c2.select_slider("Box size", options=[0.5, 1, 2, 3, 4, 5, 6], value=5, key="na_km",
                              format_func=lambda v: f"{v:g} × {v:g} km",
                              help="Each side of the square. 1 km² is about 247 acres.")
        point, problem = parse_point(text)
        if problem:
            problems.append(problem)
        if point:
            bbox = box_from_point(*point, km)
        m = base_map(point or DEMO_CENTRE, 13 if point else 11)
        if bbox:
            draw_box(m, bbox)
        out = st_folium(m, key="na_preview", height=440, use_container_width=True, returned_objects=["last_clicked"])
        click = (out or {}).get("last_clicked")
        if click and click != st.session_state.get("na_click_seen"):
            st.session_state.na_click_seen = click
            st.session_state.na_point_clicked = f"{click['lat']:.5f}, {click['lng']:.5f}"
            st.rerun()
        note("Click the map to move the box there. " + ("The white box is the area that will be processed." if bbox
                                                          else "The map opens on the Mianwali demo area."))
    else:
        m = base_map(place or DEMO_CENTRE, 14 if place else 12)
        Draw(draw_options={"polyline": False, "polygon": False, "circle": False, "marker": False,
                           "circlemarker": False,
                           "rectangle": {"shapeOptions": {"color": "#FFFFFF", "weight": 3, "fill": False}}},
             edit_options={"edit": False, "remove": True}).add_to(m)
        out = st_folium(m, key="na_draw", height=460, use_container_width=True, returned_objects=["all_drawings"])
        drawings = (out or {}).get("all_drawings") or []
        if drawings:
            ring = drawings[-1]["geometry"]["coordinates"][0]
            lons, lats = [c[0] for c in ring], [c[1] for c in ring]
            bbox = [min(lons), min(lats), max(lons), max(lats)]
        note("Click the square button on the map's left edge, then drag a box. If you draw more than one, the "
             "last box is used.")

    if bbox:
        w, h = box_size_km(bbox)
        if max(w, h) > MAX_KM:
            problems.append(f"The box is {w:.1f} × {h:.1f} km. Keep each side at most {MAX_KM} km: bigger areas "
                            "can run out of memory in the crop-type step.")
        elif min(w, h) < MIN_KM:
            problems.append(f"The box is {w:.1f} × {h:.1f} km. Make each side at least {MIN_KM} km: a smaller "
                            "box holds too few fields to sort into growth groups and to place the field-check sample.")
        lat, lon = (bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2
        outside = not (PAKISTAN["lat"][0] <= lat <= PAKISTAN["lat"][1] and PAKISTAN["lon"][0] <= lon <= PAKISTAN["lon"][1])

with st.container(border=True):
    st.subheader("When, and what to call it", anchor=False)
    c1, c2, c3 = st.columns(3)
    this_year = dt.date.today().year
    year = c1.selectbox("Year", list(range(this_year, 2018, -1)), key="na_year",
                        help="Images from 1 January to 31 December of this year, or to yesterday for this year.")
    districts = survey_districts()
    options = districts + [NOT_LISTED]
    if "na_district" not in st.session_state:
        st.session_state.na_district = "Mianwali" if "Mianwali" in options else NOT_LISTED
    district = c2.selectbox("District", options, key="na_district",
                            help="The survey district the area lies in. CropAcre tests the crop model on that "
                                 "district's surveyed fields. A district used for the first time trains the crop "
                                 "models once, which adds several minutes.")
    label = c3.text_input("Name", key="na_name", max_chars=40, placeholder="e.g. Bhakkar canal block")

    end = season_end(year)
    seasons = crop_seasons(year, end)
    name = slug(label, year) if label.strip() else ""
    if name and ((RUNS / name).exists() or (jobs.CONFIGS / f"{name}.yaml").exists()):
        problems.append(f"An area called “{run_label(name)}” already exists. Choose another name.")

    facts = [f":material/calendar_month: {fmt_date(dt.date(year, 1, 1))} to {fmt_date(end)}"]
    if bbox:
        w, h = box_size_km(bbox)
        facts.append(f":material/crop_free: {w:.1f} × {h:.1f} km, about {w * h * ACRES_PER_KM2:,.0f} acres")
    facts.append(":material/eco: Crop types for " + " and ".join(seasons) if seasons else
                 ":material/eco: No complete crop season yet")
    st.markdown(":small[:gray[" + "\u2003\u2003".join(facts) + "]]")

if bbox and outside:
    st.warning("This point is outside Pakistan. Field boundaries will work, but crop names come from a Pakistan "
               "survey and should not be trusted here.", icon=":material/public:")
if not running and (free := jobs.free_memory_gb()) < jobs.LOW_MEMORY_GB:
    st.warning(f"Only {free:.1f} GB of memory is free. The crop-type step may stop if memory runs out: close other "
               "programs before running.", icon=":material/memory:")
if not seasons:
    st.info("Crop types need a finished season: Rabi ends in April, Kharif in November. This run gets field "
            "boundaries, growth patterns and a field-check sample only.", icon=":material/info:")
if err := st.session_state.pop("na_error", None):
    problems.insert(0, err)
for p in dict.fromkeys(problems):
    st.warning(p, icon=":material/warning:")

ready = bool(bbox) and bool(name) and not problems and not running
with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    st.button("Run the pipeline", type="primary", icon=":material/play_arrow:", disabled=not ready, key="na_run",
              on_click=launch, args=(label.strip(), bbox, year, end, None if district == NOT_LISTED else district))
    if running:
        note("Another area is being processed. Wait for it to finish, or stop it above.")
    elif not ready:
        note("Choose an area and a name to start.")
    else:
        note("Downloads about a year of Sentinel-2 images, then runs every step. It uses a lot of memory: "
             "close other heavy programs while it runs.")
