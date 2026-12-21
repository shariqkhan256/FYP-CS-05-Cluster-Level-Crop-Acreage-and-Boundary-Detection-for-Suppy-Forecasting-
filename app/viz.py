"""Design tokens, map and chart building blocks shared by the dashboard pages.

Design system "Field ledger" (docs/design/DESIGN_SYSTEM.md). Three token layers:
- PRIMITIVE: raw named colours (never used directly by pages);
- TOKENS: semantic roles (ink, muted, surface, primary, status...) - pages and charts use these;
- component helpers below (note, answer, legend, ranked_bars, field_map) apply them the same way on
  every page.
app/.streamlit/config.toml carries the same semantic values for Streamlit's own widgets.

Colour rules (dataviz method):
- crops and crop groups are categorical: one fixed hue each (CROP_COLORS, GROUP_COLORS), the same
  on every map and chart, never assigned by rank; identity is always also given by a text label;
- magnitudes (NDVI, field size, confidence) use one-hue sequential ramps, light -> dark;
- status colours (not cropped, unfamiliar, too cloudy) are reserved and never reused for a crop.
"""

from __future__ import annotations

import base64
import io
import json
import warnings
from pathlib import Path

import altair as alt
import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image
from pyproj import Transformer
from scipy.signal import find_peaks

# ============================================================================ tokens
PRIMITIVE = {
    "paper": "#FFFFFF",
    "sage-100": "#EEF2EC", "sage-200": "#DCE3DA", "sage-300": "#C5CFC3",
    "loam-900": "#1B2A22", "loam-700": "#4F5B54", "loam-500": "#7A857E",
    "canal-700": "#1F6B3A", "canal-100": "#E3EFE6",
    "gold-700": "#8A5A00", "gold-100": "#F8EDD6",
    "soil-400": "#9C8F7A", "stone-500": "#6B7280", "cloud-300": "#C3C9CF",
}
P = PRIMITIVE
TOKENS = {
    # text
    "ink": P["loam-900"],          # body text, values           14.99:1 on paper
    "muted": P["loam-700"],        # notes, axis labels, legends  7.10:1 on paper, 6.27:1 on sage
    "faint": P["loam-500"],        # rules and secondary marks only (never text)
    "quiet": P["sage-300"],        # unselected bars beside a highlighted one (always value-labelled)
    # surfaces
    "surface": P["paper"],
    "surface-alt": P["sage-100"],  # sidebar, table headers
    "border": P["sage-200"],
    "grid": P["sage-200"],
    # brand
    "primary": P["canal-700"],     # actions, selected month, "this project"  6.52:1
    "primary-soft": P["canal-100"],
    "accent": P["gold-700"],       # simulated / waiting states  5.93:1
    # map
    "outline": "#FFFFFF",          # field outlines over imagery
    "selected": "#FFFFFF",         # selected field: white line on an ink halo (visible on every crop colour)
    "selected-halo": P["loam-900"],
}
# Spacing scale for st.container / st.columns gaps, and the one card style.
SPACE = {"tight": "small", "block": "medium", "section": "large"}
CARD = {"border": True}            # the only card style: 1 px sage-200 border, 10 px radius (config.toml)
MAP_HEIGHT = {"hero": 520, "page": 500, "compact": 380}

# Validated categorical order (dataviz reference palette, light-mode steps).
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
UNASSIGNED = P["cloud-300"]
# Fixed colour per crop (never by rank), from the validated palette. Within one season every crop
# has its own slot; slots are shared only by crops that never occur in the same season
# (Barseem/Jantar, Rapeseed Mustard/Sesame).
CROP_COLORS = {
    "Wheat": "#f2a600", "Rapeseed Mustard": "#6a4ce2", "Barseem": "#00b894", "Maize": "#f47230",
    "Sugarcane": "#008a17", "Rice": "#257de0", "Cotton": "#ee7fac", "Sorghum": "#ec4647",
    "Jantar": "#00b894", "Sesame (Til)": "#6a4ce2",
}
# Reserved status colours: soil for bare fields, stone for "not a surveyed crop", cloud for no data.
STATUS_COLORS = {"Unfamiliar crop": P["stone-500"], "Not cropped": P["soil-400"], "Too cloudy": P["cloud-300"]}
OTHER_LABEL = "Other or not cropped"
OTHER_COLOR = P["soil-400"]
OUTSIDE_COLOR = P["sage-300"]      # "Outside fields" sample class (points over imagery, ringed in white)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LETTERS = "ABCDEFGHIJKLMNOP"
# One-hue sequential ramps (light -> dark).
GREENS = ["#f7fcf5", "#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#41ab5d", "#238b45", "#006d2c", "#00441b"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]
RABI = {11, 12, 1, 2, 3, 4}  # Punjab winter season (wheat, etc.)
KHARIF = {5, 6, 7, 8, 9, 10}  # Punjab summer/monsoon season (rice, cotton, sugarcane, etc.)


# ----------------------------------------------------------------------------- text components
def note(text: str):
    """A one-line 'what this means' note under a chart or block.

    st.caption renders at 60 % opacity (4.46:1 on white, below WCAG AA), so notes use small markdown in the
    theme's gray text token instead (grayTextColor = muted, 7.1:1 on paper, 6.27:1 on sage)."""
    st.markdown(f":small[:gray[{text}]]")


def answer(headline: str, facts: list[tuple[str, str]] | None = None):
    """Page opener: the answer as a plain sentence, then the supporting facts as icon + text notes
    (icon: a Material Symbol name such as "grid_on")."""
    st.title(headline, anchor=False)
    if facts:  # one line of text that wraps naturally on a phone; em spaces, not dots, between facts
        st.markdown(":small[:gray[" + "\u2003\u2003".join(f":material/{icon}: {text}" for icon, text in facts) + "]]")


def empty_state(title: str, body: str, *, icon: str = "hourglass_empty", page: str | None = None,
                label: str | None = None, border: bool = True):
    """What is missing, why, and the next step, placed where the missing content would be (NN/g; Carbon
    empty-state pattern). `page` is an app_pages path for the next step's link."""
    with st.container(border=border):
        if border:
            st.subheader(title, anchor=False, icon=f":material/{icon}:")
        else:  # inside a card that already has a heading: one level quieter
            st.markdown(f":material/{icon}: **{title}**")
        st.markdown(body)
        if page:
            st.page_link(page, label=label or "Open", icon=":material/arrow_forward:")


def fmt_date(d) -> str:
    """'13 Dec 2026' (plain dates for managers; no ISO strings in the UI)."""
    t = pd.Timestamp(d)
    return f"{t.day} {t:%b %Y}"


def fmt_acres(a: float) -> str:
    return f"{a:,.0f} acres"


# ----------------------------------------------------------------------------- colour utils
def hex_rgb(h: str, a: int = 255) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def ramp_rgb(values: np.ndarray, vmin: float, vmax: float, ramp: list[str]) -> np.ndarray:
    """Map values to colours on a sequential ramp; returns uint8 [..., 3]."""
    stops = np.array([hex_rgb(c)[:3] for c in ramp], dtype=np.float32)
    t = np.clip((np.asarray(values, dtype=np.float32) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    pos = t * (len(ramp) - 1)
    out = np.stack([np.interp(pos, np.arange(len(ramp)), stops[:, c]) for c in range(3)], axis=-1)
    return np.nan_to_num(out).astype(np.uint8)


def group_color(i: int) -> str:
    return GROUP_COLORS[i] if 0 <= i < len(GROUP_COLORS) else UNASSIGNED


# ----------------------------------------------------------------------------- rasters
def _png_url(rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False)
def grid_corners(meta_path: str):
    """Image corners (BL, TL, TR, BR) in lon/lat for a BitmapLayer, plus the view centre."""
    g = json.loads(Path(meta_path).read_text())["grid"]
    a, _, c, _, e, f = g["transform"]
    x0, y1 = c, f
    x1, y0 = c + a * g["width"], f + e * g["height"]
    t = Transformer.from_crs(g["crs"], 4326, always_xy=True)
    corners = [list(t.transform(x0, y0)), list(t.transform(x0, y1)), list(t.transform(x1, y1)),
               list(t.transform(x1, y0))]
    return corners, float(np.mean([p[0] for p in corners])), float(np.mean([p[1] for p in corners]))


@st.cache_data(show_spinner=False, max_entries=8)
def season_image(rd: str, mtime: float) -> str | None:
    """The season's true-colour composite (rgb.png written by the pipeline) as a data URL. Cheap: maps
    that only need this background no longer wait for the monthly composites in season_products()."""
    p = Path(rd) / "rgb.png"
    return ("data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()) if p.exists() else None


@st.cache_data(show_spinner=False, max_entries=4)
def season_products(rd: str, mtime: float) -> dict:
    """Monthly true-colour and NDVI composites of the cloud-masked Sentinel-2 cube, the annual peak
    NDVI and per-month cropland statistics. `mtime` invalidates the cache when the run is redone."""
    rdp = Path(rd)
    meta = json.loads((rdp / "s2_meta.json").read_text())
    cube = np.load(rdp / "s2_cube.npz")["cube"]  # uint16 [T, B, H, W], 0 = missing
    bi = {b: i for i, b in enumerate(meta["bands"])}
    dates = pd.to_datetime(meta["dates"])
    lab = np.load(rdp / "labels.npz")
    u = int(lab["upsample"])
    cropland = lab["labels"][u // 2::u, u // 2::u] > 0

    def refl(t, band):
        a = cube[t, bi[band]].astype(np.float32)
        a[a == 0] = np.nan
        return a / 10000.0

    # one stretch for the whole year, so months are comparable
    sample = cube[:, [bi["B04"], bi["B03"], bi["B02"]], ::4, ::4].astype(np.float32)
    sample[sample == 0] = np.nan
    lo = np.nanpercentile(sample, 2, axis=(0, 2, 3)) / 1e4
    hi = np.nanpercentile(sample, 98, axis=(0, 2, 3)) / 1e4

    def rgb_png(r, g, b):
        rgb = np.stack([r, g, b], -1)
        valid = np.isfinite(rgb).all(-1)
        x = np.clip((rgb - lo) / (hi - lo), 0, 1) ** (1 / 1.15)
        rgba = np.zeros(rgb.shape[:2] + (4,), np.uint8)
        rgba[..., :3] = np.nan_to_num(x * 255).astype(np.uint8)
        rgba[..., 3] = np.where(valid, 255, 0)
        return _png_url(rgba)

    def ndvi_png(nd):
        rgba = np.zeros(nd.shape + (4,), np.uint8)
        rgba[..., :3] = ramp_rgb(nd, 0.05, 0.9, GREENS)
        rgba[..., 3] = np.where(np.isfinite(nd), 255, 0)
        return _png_url(rgba)

    months = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for m in range(1, 13):
            t = np.where(dates.month == m)[0]
            if len(t) == 0:
                months.append(dict(month=m, n_dates=0))
                continue
            r, g, b, n = (np.nanmedian(refl(t, k), axis=0) for k in ("B04", "B03", "B02", "B08"))
            nd = (n - r) / (n + r)
            v = nd[cropland & np.isfinite(nd)]
            months.append(dict(month=m, n_dates=int(len(t)), rgb=rgb_png(r, g, b), ndvi=ndvi_png(nd),
                               ndvi_mean=float(v.mean()) if v.size else None,
                               green_share=float((v > 0.5).mean()) if v.size else None,
                               dates=[str(d.date()) for d in dates[t]]))
        nd_all = (refl(slice(None), "B08") - refl(slice(None), "B04")) / (refl(slice(None), "B08") + refl(slice(None), "B04"))
        peak = np.nanpercentile(nd_all, 90, axis=0)
    rgb_year = rdp / "rgb.png"
    return dict(months=months, peak_ndvi=ndvi_png(peak),
                rgb_year=("data:image/png;base64," + base64.b64encode(rgb_year.read_bytes()).decode())
                if rgb_year.exists() else None)


# ----------------------------------------------------------------------------- fields + maps
@st.cache_data(show_spinner=False, max_entries=8)
def field_features(path: str, mtime: float) -> list[dict]:
    """Field polygons in lon/lat as GeoJSON features keyed by field id (geometry only, cached)."""
    f = gpd.read_file(path)[["field_id", "geometry"]].to_crs(4326)
    gj = json.loads(f.to_json(drop_id=True))
    return [{"fid": int(ft["properties"]["field_id"]), "geometry": ft["geometry"]} for ft in gj["features"]]


def _quoted(s: str) -> str:
    # pydeck 0.9.3 turns any plain string argument into a JS expression ("@@=" + value). It only
    # recognises "data/image" (not "data:image") as an image, so a data URL would be evaluated as code
    # -> 'Unexpected ":" at character 4' in the browser. Quoting makes pydeck pass it through as text.
    return "'" + s + "'"


def field_map(rd: Path, *, fields: pd.DataFrame | None, fill: dict | None = None,
              background: str | None = None, tooltip: dict | None = None, outline=(255, 255, 255, 210),
              highlight: int | None = None, extra_layers: list | None = None, height: int = 560,
              key: str | None = None, alt: str = "Field map", selectable: bool = False, zoom: float = 13.4,
              center: tuple[float, float] | None = None):
    """Satellite/raster background + field polygons.

    fill: field_id -> [r, g, b, a]; tooltip: {"Label": column} shown on hover (values from `fields`).
    Returns the pydeck selection state when `selectable`.
    """
    corners, lon, lat = grid_corners(str(rd / "s2_meta.json"))
    if center is not None:
        lat, lon = center
    layers = []
    if background:
        layers.append(pdk.Layer("BitmapLayer", id="raster", image=_quoted(background), bounds=corners))
    if fields is not None and len(fields):
        feats = field_features(str(rd / "fields.gpkg"), (rd / "fields.gpkg").stat().st_mtime)
        tooltip = tooltip or {"Field": "field_id", "Acres": "acres"}
        cols = [c for c in dict.fromkeys(["field_id", *tooltip.values()]) if c in fields]
        attrs = fields[cols].copy()
        for c in attrs.columns:
            if attrs[c].dtype.kind == "f":
                attrs[c] = attrs[c].round(2)
        attrs = attrs.astype(object).where(attrs.notna(), "–").set_index("field_id", drop=False)
        rec = attrs.to_dict(orient="index")
        data = []
        for ft in feats:
            p = rec.get(ft["fid"])
            if p is None:
                continue
            d = {"type": "Feature", "geometry": ft["geometry"], "properties": {}}
            d.update({k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()})
            d["_fill"] = (fill or {}).get(ft["fid"], [255, 255, 255, 0])
            data.append(d)
        layers.append(pdk.Layer(
            "GeoJsonLayer", id="fields", data=data, pickable=True, stroked=True, filled=True,
            get_fill_color="_fill", get_line_color=list(outline), line_width_min_pixels=1,
            auto_highlight=True, highlight_color=[255, 255, 255, 90]))
        if highlight is not None:
            sel = [d for d in data if d["field_id"] == highlight]
            if sel:  # ink halo under a white line: visible on every crop colour and on imagery
                for lid, col, w in (("selected-halo", TOKENS["selected-halo"], 6), ("selected", TOKENS["selected"], 3)):
                    layers.append(pdk.Layer("GeoJsonLayer", id=lid, data=sel, stroked=True, filled=False,
                                            get_line_color=hex_rgb(col), line_width_min_pixels=w))
        tip = "".join(f"<div style='display:flex;gap:10px;justify-content:space-between'>"
                      f"<span style='color:{TOKENS['muted']}'>{lbl}</span><b>{{{col}}}</b></div>"
                      for lbl, col in tooltip.items())
    else:
        tip = None
    layers += extra_layers or []
    deck = pdk.Deck(layers=layers, map_provider="carto", map_style=pdk.map_styles.CARTO_LIGHT,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    tooltip={"html": tip, "style": {"fontSize": "13px", "padding": "8px 10px", "backgroundColor": TOKENS["surface"],
                                                    "color": TOKENS["ink"], "border": f"1px solid {TOKENS['border']}",
                                                    "borderRadius": "8px", "fontFamily": "'Atkinson Hyperlegible Next', sans-serif",
                                                    "boxShadow": "0 2px 8px rgba(27,42,34,.15)", "minWidth": "150px"}}
                    if tip else None)
    if selectable:
        return st.pydeck_chart(deck, height=height, key=key, alt=alt, on_select="rerun",
                               selection_mode="single-object")
    return st.pydeck_chart(deck, height=height, key=key, alt=alt)


def selected_field(event, layer: str = "fields") -> int | None:
    """Field id from a pydeck selection state (the chart's return value or st.session_state[key])."""
    if event is None:
        return None
    try:
        sel = event["selection"] if isinstance(event, dict) or hasattr(event, "keys") else event.selection
        objs = (sel["objects"] if hasattr(sel, "keys") else sel.objects).get(layer) or []
    except (AttributeError, KeyError, TypeError):
        return None
    if not objs:
        return None
    o = objs[0]
    v = o.get("field_id", (o.get("properties") or {}).get("field_id"))
    return int(v) if v is not None else None


def fill_by_category(fields: pd.DataFrame, col: str, colors: dict, alpha: int = 165) -> dict:
    return {int(f): hex_rgb(colors.get(v, UNASSIGNED), alpha) for f, v in zip(fields.field_id, fields[col])}


def fill_by_value(fields: pd.DataFrame, col: str, vmin: float, vmax: float, ramp: list[str],
                  alpha: int = 190) -> dict:
    rgb = ramp_rgb(fields[col].to_numpy(dtype=float), vmin, vmax, ramp)
    return {int(f): [*map(int, c), alpha] for f, c in zip(fields.field_id, rgb)}


# ----------------------------------------------------------------------------- legends
def legend(items: list[tuple[str, str]], title: str | None = None):
    """Categorical legend: (label, hex colour) chips. Labels carry identity, never colour alone."""
    chips = "".join(
        "<span style='display:inline-flex;align-items:center;gap:6px;margin:0 14px 4px 0;font-size:13px;"
        f"color:{TOKENS['ink']}'><span style='width:12px;height:12px;border-radius:3px;background:{c};"
        f"display:inline-block;box-shadow:0 0 0 1px rgba(27,42,34,.25)'></span>{lbl}</span>" for lbl, c in items)
    head = (f"<span style='font-size:13px;color:{TOKENS['muted']};margin-right:12px'>{title}</span>"
            if title else "")
    st.html(f"<div style='line-height:1.8'>{head}{chips}</div>")


def ramp_legend(ramp: list[str], vmin: float, vmax: float, label: str, fmt: str = "{:.1f}",
                low: str | None = None, high: str | None = None):
    """Sequential legend; low/high replace the numbers with words ('bare soil' -> 'dense crop')."""
    grad = ", ".join(ramp)
    st.html(
        f"<div style='display:flex;align-items:center;gap:10px;font-size:13px;color:{TOKENS['muted']}'>"
        f"<span>{label}</span><span>{low or fmt.format(vmin)}</span>"
        f"<span style='flex:0 0 200px;height:10px;border-radius:5px;background:linear-gradient(90deg,{grad});"
        "box-shadow:0 0 0 1px rgba(27,42,34,.15)'></span>"
        f"<span>{high or fmt.format(vmax)}</span></div>")


def ranked_bars(d: pd.DataFrame, label: str, value: str, colors: dict, *, order: list[str] | None = None,
                fmt: str = ",.0f", suffix: str = "", height_per_bar: int = 26, xmax: float | None = None,
                tooltip: list | None = None, alt_text: str = "Ranked bars") -> None:
    """Horizontal bars, one per category, every bar named and directly labelled (labels are never
    dropped for lack of room: the chart grows instead)."""
    order = order or d.sort_values(value, ascending=False)[label].tolist()
    y = alt.Y(f"{label}:N", sort=order, title=None,
              axis=alt.Axis(labelLimit=180, labelOverlap=False, labelColor=TOKENS["ink"], labelFontSize=13,
                            ticks=False, domain=False, labelPadding=8))
    x = alt.X(f"{value}:Q", title=None, axis=None,
              scale=alt.Scale(domain=[0, xmax or float(d[value].max()) * 1.18]))
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=max(10, height_per_bar - 10)).encode(
        x=x, y=y, color=alt.Color(f"{label}:N", scale=alt.Scale(domain=order, range=[colors.get(c, UNASSIGNED)
                                                                                     for c in order]), legend=None),
        tooltip=tooltip or [alt.Tooltip(f"{label}:N", title="Crop"), alt.Tooltip(f"{value}:Q", format=fmt)])
    text = bars.mark_text(align="left", dx=6, fontSize=13).encode(
        text=alt.Text(f"{value}:Q", format=fmt), color=alt.value(TOKENS["ink"]))
    chart = (bars + text).properties(height=height_per_bar * len(order) + 8)
    if suffix:
        chart = (bars + text.encode(text=alt.Text("_lab:N")).transform_calculate(
            _lab=f"format(datum['{value}'], '{fmt}') + '{suffix}'")).properties(height=height_per_bar * len(order) + 8)
    st.altair_chart(chart.configure_view(stroke=None), alt=alt_text)


# ----------------------------------------------------------------------------- crop groups
def _season_of(month: int) -> str:
    return "rabi" if month in RABI else "kharif"


def describe_groups(fields: pd.DataFrame, series: pd.DataFrame, col: str = "cluster") -> pd.DataFrame:
    """Human-readable description of each crop group from its mean NDVI profile.

    A season counts when the group's mean NDVI peak in it reaches 0.40 (moderate canopy); 0.30-0.40 is
    reported as 'light'. Rabi = Nov-Apr, kharif = May-Oct (Punjab cropping seasons). These describe the
    cropping pattern only; crop names need VGreen ground truth.
    """
    s = series[series["index"] == "NDVI"].merge(fields[["field_id", col]], on="field_id")
    s = s[s[col] >= 0]
    rows = []
    for g, d in s.groupby(col):
        prof = d.groupby("date")["value"].mean().sort_index()
        v = prof.to_numpy()
        pk, _ = find_peaks(np.r_[0, v, 0], prominence=0.06)
        pk = pk - 1
        peaks = {"rabi": 0.0, "kharif": 0.0}
        peak_month = {"rabi": None, "kharif": None}
        for i in pk:
            sname = _season_of(prof.index[i].month)
            if v[i] > peaks[sname]:
                peaks[sname], peak_month[sname] = float(v[i]), prof.index[i].month
        r, k = peaks["rabi"], peaks["kharif"]
        if max(r, k) < 0.40:
            pattern = "Low vegetation (fallow, orchard or sparse crop)"
        elif r >= 0.40 and k >= 0.40:
            pattern = "Double-cropped, " + ("rabi-dominant" if r >= k else "kharif-dominant")
        elif r >= k:
            pattern = "Rabi crop" + (", light kharif" if k >= 0.30 else "")
        else:
            pattern = "Kharif crop" + (", light rabi" if r >= 0.30 else "")
        main = "rabi" if r >= k else "kharif"
        fg = fields[fields[col] == g]
        rows.append(dict(
            group=int(g), letter=LETTERS[int(g)] if int(g) < len(LETTERS) else str(g),
            pattern=pattern, color=group_color(int(g)),
            peak_month=MONTHS[peak_month[main] - 1] if peak_month[main] else "–",
            peak_ndvi=max(r, k), rabi_peak=r, kharif_peak=k,
            fields=int(len(fg)), acres=float(fg["acres"].sum()), median_acres=float(fg["acres"].median())))
    out = pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
    out["label"] = "Group " + out["letter"]
    out["share"] = out["acres"] / out["acres"].sum()
    return out


def crop_calendar(fields: pd.DataFrame, series: pd.DataFrame, desc: pd.DataFrame,
                  col: str = "cluster") -> pd.DataFrame:
    """Growing windows per group from its mean NDVI profile: for each season peak, green-up and
    senescence are where NDVI crosses half-way between the surrounding minimum and the peak."""
    s = series[series["index"] == "NDVI"].merge(fields[["field_id", col]], on="field_id")
    rows = []
    for g, d in s[s[col] >= 0].groupby(col):
        prof = d.groupby("date")["value"].mean().sort_index()
        v, t = prof.to_numpy(), prof.index
        pk, _ = find_peaks(np.r_[0, v, 0], prominence=0.06)
        for i in pk - 1:
            if v[i] < 0.30:
                continue
            # Baseline = the season's bare-soil level (global minimum of the curve), not the local
            # minimum: a rabi crop sown the previous autumn is already green on 1 January, and the
            # local minimum would then start its window weeks too late.
            lo_l = lo_r = float(v.min())
            thr_l, thr_r = lo_l + 0.5 * (v[i] - lo_l), lo_r + 0.5 * (v[i] - lo_r)
            a = i
            while a > 0 and v[a - 1] >= thr_l:
                a -= 1
            b = i
            while b < len(v) - 1 and v[b + 1] >= thr_r:
                b += 1
            lab = desc.set_index("group").loc[int(g), "label"]
            rows.append(dict(group=int(g), label=lab, season=_season_of(t[i].month).capitalize(),
                             start=t[a], peak=t[i], end=t[b], peak_ndvi=float(v[i])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- season timeline
TIMELINE_LABEL_W = 132   # y-axis width shared by the two timeline charts, so their time axes line up


def timeline_domain(year: int, cal: pd.DataFrame | None) -> list[pd.Timestamp]:
    a, b = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
    if cal is not None and len(cal):
        a, b = min(a, pd.Timestamp(cal["start"].min())), max(b, pd.Timestamp(cal["end"].max()))
    return [a, b]


def _rule(latest: pd.Timestamp, label: bool):
    d = pd.DataFrame({"d": [latest], "t": [f"Newest image {latest.day} {latest:%b}"]})
    r = alt.Chart(d).mark_rule(color=TOKENS["ink"], strokeDash=[4, 3], strokeWidth=1.5).encode(
        x="d:T", tooltip=[alt.Tooltip("d:T", format="%d %b %Y", title="Newest satellite image")])
    if not label:
        return r
    # above the plot (y = 0 is the 100 % line; no month reaches it), so it never crosses the curve on a phone
    return r + r.mark_text(align="right", dx=-6, dy=-4, baseline="bottom", fontSize=12, color=TOKENS["ink"]).encode(
        y=alt.value(0), text="t:N")


def green_timeline(months: pd.DataFrame, domain: list, latest: pd.Timestamp) -> alt.LayerChart:
    """Share of cropland that is green, month by month (an area under a line: change over time). Only each
    season's peak and the newest month carry a number, so labels never collide on a phone."""
    x = alt.X("m:T", title=None, scale=alt.Scale(domain=domain), axis=None)
    y = alt.Y("green:Q", title="Green cropland", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", tickCount=2, labelColor=TOKENS["muted"], titleColor=TOKENS["muted"],
                            gridColor=TOKENS["grid"], domain=False, ticks=False, minExtent=TIMELINE_LABEL_W,
                            maxExtent=TIMELINE_LABEL_W, titleAngle=0, titleAlign="left", titleX=-TIMELINE_LABEL_W,
                            titleY=-10, titleFontWeight="normal"))
    tip = [alt.Tooltip("label:N", title="Month"), alt.Tooltip("green:Q", format=".0%", title="Green cropland"),
           alt.Tooltip("n:Q", title="Cloud-free images")]
    d = months.copy()
    if len(d):
        season = d.m.dt.month.map(lambda m: "kharif" if m in KHARIF else "rabi")
        peak = d.groupby(season)["green"].transform("max") == d["green"]
        d["show"] = np.where(peak | (d.m == d.m.max()), d["green"], np.nan)
    base = alt.Chart(d).encode(x=x, y=y)
    area = base.mark_area(color=GREENS[2], opacity=0.6, interpolate="monotone")
    line = base.mark_line(color=GREENS[6], strokeWidth=2, interpolate="monotone")
    pts = base.mark_point(filled=True, size=40, color=GREENS[6], stroke="white", strokeWidth=1).encode(tooltip=tip)
    lab = base.transform_filter("isValid(datum.show)").mark_text(dy=-10, fontSize=11, color=TOKENS["ink"]).encode(
        text=alt.Text("show:Q", format=".0%"))
    # fit-x: Streamlit's default "fit" squeezes the axis title and labels into the 110 px and flattens the plot
    return alt.layer(area, line, pts, lab, _rule(latest, True)).properties(
        height=110, autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))


def crop_timeline(cal: pd.DataFrame, colors: dict, domain: list, latest: pd.Timestamp,
                  label_col: str = "crop") -> alt.LayerChart:
    """Green window of each crop (or group): bar from green-up to end, dot at the greenest point, the
    crop-type seasons shaded behind."""
    by = ["start", "acres"] if "acres" in cal else ["start"]
    order = cal.sort_values(by, ascending=[True] + [False] * (len(by) - 1)).drop_duplicates(label_col)[label_col].tolist()
    y = alt.Y(f"{label_col}:N", sort=order, title=None,
              axis=alt.Axis(labelOverlap=False, labelColor=TOKENS["ink"], labelFontSize=13, ticks=False, domain=False,
                            labelPadding=8, labelLimit=TIMELINE_LABEL_W - 10, minExtent=TIMELINE_LABEL_W,
                            maxExtent=TIMELINE_LABEL_W))
    x = alt.X("start:T", title=None, scale=alt.Scale(domain=domain),
              axis=alt.Axis(format="%b", tickCount="month", labelColor=TOKENS["muted"], gridColor=TOKENS["grid"],
                            domain=False, labelExpr="timeFormat(datum.value, '%b') == 'Jan' ? "
                                                    "timeFormat(datum.value, '%b %Y') : timeFormat(datum.value, '%b')"))
    tip = [alt.Tooltip(f"{label_col}:N", title="Crop"), alt.Tooltip("season:N", title="Season"),
           alt.Tooltip("start:T", format="%b %Y", title="Green from"),
           alt.Tooltip("end:T", format="%b %Y", title="Green until"),
           alt.Tooltip("peak:T", format="%b %Y", title="Greenest")]
    if "acres" in cal:
        tip.append(alt.Tooltip("acres:Q", format=",.0f", title="Acres"))
    layers = []
    if "s_start" in cal:
        seasons = cal.groupby("season").agg(a=("s_start", "min"), b=("s_end", "max")).reset_index()
        layers += [alt.Chart(seasons).mark_rect(color=TOKENS["surface-alt"], opacity=0.8).encode(
                       x=alt.X("a:T", scale=alt.Scale(domain=domain)), x2="b:T"),
                   alt.Chart(seasons).mark_text(align="left", baseline="bottom", dx=6, dy=-2, fontSize=12,
                                                color=TOKENS["muted"]).encode(x="a:T", y=alt.value(0), text="season:N")]
    bars = alt.Chart(cal).mark_bar(height=14, cornerRadius=4).encode(
        x=x, x2="end:T", y=y, tooltip=tip,
        color=alt.Color(f"{label_col}:N", scale=alt.Scale(domain=order, range=[colors.get(c, UNASSIGNED) for c in order]),
                        legend=None))
    peak = alt.Chart(cal).mark_point(filled=True, size=60, color="white", stroke=TOKENS["ink"], strokeWidth=1.5
                                     ).encode(x="peak:T", y=y, tooltip=tip)
    return alt.layer(*layers, bars, peak, _rule(latest, False)).properties(
        height=30 * len(order) + 10, padding={"top": 16})


def month_table(sp: dict, year: int) -> pd.DataFrame:
    """season_products months as rows for green_timeline (months with cloud-free images only)."""
    rows = []
    for x in sp["months"]:
        if not x["n_dates"] or x.get("green_share") is None:
            continue
        a = pd.Timestamp(year, x["month"], 1)
        rows.append(dict(a=a + pd.Timedelta(days=3), b=a + pd.offsets.MonthEnd(0) - pd.Timedelta(days=3),
                         m=a + pd.Timedelta(days=14), green=x["green_share"], n=x["n_dates"],
                         label=f"{MONTHS[x['month'] - 1]} {year}"))
    return pd.DataFrame(rows)


def season_products_loading(rd: Path, height: int = 130) -> dict:
    """season_products with a loading state in place: a skeleton and one line saying why it takes a while
    (first visit only), both cleared when the composites are ready (Carbon loading pattern)."""
    msg = st.empty()
    msg.markdown(":small[:gray[:material/hourglass_top: Building this year's monthly satellite images (first visit "
                 "only, about a minute)…]]")
    with st.skeleton(height=height):
        sp = season_products(str(rd), (rd / "s2_cube.npz").stat().st_mtime)
    msg.empty()
    return sp
