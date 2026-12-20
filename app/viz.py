"""Map and chart building blocks shared by the dashboard pages.

Colour rules (dataviz method):
- crop groups are categorical: fixed hue order (GROUP_COLORS), the same hue for a group on every map
  and chart, never re-cycled; identity is also given by the group letter in legends and tooltips.
- magnitudes (NDVI, field size, boundary strength) use one-hue sequential ramps, light -> dark.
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

# Validated categorical order (light-mode steps; see app/.streamlit/config.toml for dark).
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
UNASSIGNED = "#9aa0a6"
# Fixed colour per crop (never by rank), from the validated palette. Within one season every crop
# has its own slot; slots are shared only by crops that never occur in the same season
# (Barseem/Jantar, Rapeseed Mustard/Sesame).
CROP_COLORS = {
    "Wheat": "#f2a600", "Rapeseed Mustard": "#6a4ce2", "Barseem": "#00b894", "Maize": "#f47230",
    "Sugarcane": "#008a17", "Rice": "#257de0", "Cotton": "#ee7fac", "Sorghum": "#ec4647",
    "Jantar": "#00b894", "Sesame (Til)": "#6a4ce2",
}
STATUS_COLORS = {"Unfamiliar crop": "#7d848c", "Not cropped": "#d9dcdf", "Too cloudy": "#b9bec4"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LETTERS = "ABCDEFGHIJKLMNOP"
# One-hue sequential ramps (light -> dark).
GREENS = ["#f7fcf5", "#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#41ab5d", "#238b45", "#006d2c", "#00441b"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]
RABI = {11, 12, 1, 2, 3, 4}  # Punjab winter season (wheat, etc.)
KHARIF = {5, 6, 7, 8, 9, 10}  # Punjab summer/monsoon season (rice, cotton, sugarcane, etc.)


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


@st.cache_data(show_spinner="Building monthly satellite composites (first load only)…", max_entries=4)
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
              key: str | None = None, alt: str = "Field map", selectable: bool = False, zoom: float = 13.4):
    """Satellite/raster background + field polygons.

    fill: field_id -> [r, g, b, a]; tooltip: {"Label": column} shown on hover (values from `fields`).
    Returns the pydeck selection state when `selectable`.
    """
    corners, lon, lat = grid_corners(str(rd / "s2_meta.json"))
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
            if sel:
                layers.append(pdk.Layer("GeoJsonLayer", id="selected", data=sel, stroked=True, filled=False,
                                        get_line_color=[255, 221, 0, 255], line_width_min_pixels=3))
        tip = "".join(f"<div><span style='opacity:.7'>{lbl}</span> <b>{{{col}}}</b></div>"
                      for lbl, col in tooltip.items())
    else:
        tip = None
    layers += extra_layers or []
    deck = pdk.Deck(layers=layers, map_provider="carto", map_style=pdk.map_styles.CARTO_LIGHT,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    tooltip={"html": tip, "style": {"fontSize": "12px", "padding": "6px 8px"}} if tip else None)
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
    """Categorical legend: (label, hex colour) chips. Labels carry identity, not colour alone."""
    chips = "".join(
        "<span style='display:inline-flex;align-items:center;gap:6px;margin:0 16px 4px 0;font-size:13px'>"
        f"<span style='width:13px;height:13px;border-radius:3px;background:{c};display:inline-block;"
        f"box-shadow:0 0 0 1px rgba(0,0,0,.18)'></span>{lbl}</span>" for lbl, c in items)
    head = f"<span style='font-size:12px;opacity:.7;margin-right:12px'>{title}</span>" if title else ""
    st.html(f"<div style='line-height:1.7'>{head}{chips}</div>")


def ramp_legend(ramp: list[str], vmin: float, vmax: float, label: str, fmt: str = "{:.1f}"):
    grad = ", ".join(ramp)
    st.html(
        "<div style='display:flex;align-items:center;gap:10px;font-size:12px'>"
        f"<span style='opacity:.7'>{label}</span><span>{fmt.format(vmin)}</span>"
        f"<span style='flex:0 0 220px;height:10px;border-radius:5px;background:linear-gradient(90deg,{grad});"
        "box-shadow:0 0 0 1px rgba(0,0,0,.12)'></span>"
        f"<span>{fmt.format(vmax)}</span></div>")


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


def group_scale(desc: pd.DataFrame) -> alt.Scale:
    return alt.Scale(domain=desc["label"].tolist(), range=desc["color"].tolist())


def profile_chart(fields: pd.DataFrame, series: pd.DataFrame, desc: pd.DataFrame, index: str = "NDVI",
                  col: str = "cluster", height: int = 300, highlight_month: int | None = None) -> alt.LayerChart:
    s = series[series["index"] == index].merge(fields[["field_id", col]], on="field_id")
    s = s[s[col] >= 0]
    prof = s.groupby([col, "date"])["value"].agg(["mean", "std"]).reset_index()
    prof = prof.merge(desc[["group", "label", "pattern"]], left_on=col, right_on="group")
    prof["lo"], prof["hi"] = prof["mean"] - prof["std"], prof["mean"] + prof["std"]
    color = alt.Color("label:N", scale=group_scale(desc), title=None, legend=alt.Legend(orient="top"))
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%b", tickCount="month", grid=False))
    color = alt.Color("label:N", scale=group_scale(desc), title=None,
                      legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=3, symbolOpacity=1))
    band = alt.Chart(prof).mark_area(opacity=0.14).encode(x=x, y="lo:Q", y2="hi:Q", color=color)
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    line = alt.Chart(prof).mark_line(strokeWidth=2.2).encode(
        x=x, y=alt.Y("mean:Q", title=f"{index} (field mean)", axis=alt.Axis(gridOpacity=0.4)), color=color)
    pts = line.mark_point(filled=True, size=60).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("label:N", title="Group"), alt.Tooltip("pattern:N", title="Pattern"),
                 alt.Tooltip("date:T", format="%d %b %Y", title="Date"),
                 alt.Tooltip("mean:Q", format=".2f", title=f"Mean {index}")]).add_params(hover)
    rule = alt.Chart(prof).mark_rule(color="#888", strokeDash=[3, 3]).encode(x="date:T").transform_filter(hover)
    layers = [line, band, rule, pts]  # line first: the merged legend takes its symbol from the line
    if highlight_month:
        year = prof["date"].min().year
        span = pd.DataFrame({"a": [pd.Timestamp(year, highlight_month, 1)],
                             "b": [pd.Timestamp(year, highlight_month, 1) + pd.offsets.MonthEnd(1)]})
        layers.insert(0, alt.Chart(span).mark_rect(opacity=0.12, color="#15803D").encode(x="a:T", x2="b:T"))
    return alt.layer(*layers).properties(height=height)


def calendar_chart(cal: pd.DataFrame, desc: pd.DataFrame, height: int | None = None) -> alt.LayerChart:
    if cal.empty:
        return alt.Chart(pd.DataFrame()).mark_text()
    color = alt.Color("label:N", scale=group_scale(desc), legend=None)
    y = alt.Y("label:N", title=None, sort=desc["label"].tolist(), axis=alt.Axis(labelFontWeight="bold"))
    year = int(pd.Timestamp(cal["peak"].min()).year)
    x = alt.X("start:T", title=None, axis=alt.Axis(format="%b", tickCount="month", gridOpacity=0.4),
              scale=alt.Scale(domain=[f"{year}-01-01", f"{year}-12-31"]))
    tip = [alt.Tooltip("label:N", title="Group"), alt.Tooltip("season:N", title="Season"),
           alt.Tooltip("start:T", format="%d %b", title="Green-up"),
           alt.Tooltip("peak:T", format="%d %b", title="Peak"), alt.Tooltip("end:T", format="%d %b", title="Harvest / senescence"),
           alt.Tooltip("peak_ndvi:Q", format=".2f", title="Peak NDVI")]
    bars = alt.Chart(cal).mark_bar(height=20, cornerRadius=4).encode(
        x=x, x2="end:T", y=y, color=color, opacity=alt.Opacity("peak_ndvi:Q", scale=alt.Scale(domain=[0.3, 0.8], range=[0.45, 1]), legend=None),
        tooltip=tip)
    peak = alt.Chart(cal).mark_point(shape="diamond", filled=True, size=90, color="white",
                                     stroke="#333", strokeWidth=1).encode(x="peak:T", y=y, tooltip=tip)
    txt = alt.Chart(cal).mark_text(align="left", dx=6, dy=-14, fontSize=11, color="#555").encode(
        x="start:T", y=y, text="season:N")
    return alt.layer(bars, peak, txt).properties(height=height or 70 + 56 * cal["label"].nunique())
