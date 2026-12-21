"""Exports offered in the header's Export menu: area report (PDF), fields and crops (CSV), boundaries (GeoJSON)
and the field-check sheet (CSV).

Plain functions with no Streamlit calls: st.download_button runs them on its own thread when clicked, so
nothing is built unless someone asks for it. Everything comes from the run's files; nothing is simulated.
"""

from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from croptype_view import STATUS_LABEL
from fieldcheck import FILLED
from viz import CROP_COLORS, OTHER_COLOR, STATUS_COLORS, TOKENS, UNASSIGNED, group_color, LETTERS



def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _seasons(rd: Path) -> list[dict]:
    return (_json(rd / "croptype.json") or {}).get("seasons") or []


def _crop_table(rd: Path, S: dict) -> pd.DataFrame:
    p = pd.read_parquet(rd / f"croptype_{S['key']}.parquet")
    p["class"] = np.where(p.status == "ok", p.crop, p.status.map(STATUS_LABEL).fillna(p.status))
    return p


def fields_table(rd: Path) -> pd.DataFrame:
    """One row per field: areas, coordinates, growth group and the crop of every season with its confidence."""
    g = gpd.read_file(rd / "fields.gpkg")
    pt = g.geometry.representative_point().to_crs(4326)
    out = pd.DataFrame({"field_id": g.field_id.astype(int), "lat": pt.y.round(6), "lon": pt.x.round(6),
                        "acres": g.acres.round(3), "kanal": g.kanal.round(2), "hectares": g.hectares.round(4)})
    fc = rd / "fields_crop.gpkg"
    if fc.exists():
        cl = gpd.read_file(fc, ignore_geometry=True)[["field_id", "cluster"]]
        cl["growth_group"] = cl.cluster.map(lambda i: f"Group {LETTERS[int(i)]}" if 0 <= i < len(LETTERS) else "")
        out = out.merge(cl[["field_id", "growth_group"]], on="field_id", how="left")
    for S in _seasons(rd):
        p = _crop_table(rd, S)[["field_id", "class", "confidence"]]
        p = p.rename(columns={"class": f"crop_{S['key']}", "confidence": f"confidence_{S['key']}"})
        p[f"confidence_{S['key']}"] = p[f"confidence_{S['key']}"].round(3)
        out = out.merge(p, on="field_id", how="left")
    out["google_maps"] = "https://maps.google.com/?q=" + out.lat.astype(str) + "," + out.lon.astype(str)
    return out


def fields_csv(rd: Path) -> bytes:
    return fields_table(rd).to_csv(index=False).encode()


def fields_geojson(rd: Path) -> str:
    g = gpd.read_file(rd / "fields.gpkg")
    keep = [c for c in ("field_id", "acres", "kanal", "hectares", "geometry") if c in g]
    return g[keep].to_crs(4326).to_json()


def sample_sheet(rd: Path) -> bytes:
    """The field-check sheet with whatever has been filled in so far (visit mode or upload)."""
    p = rd / FILLED if (rd / FILLED).exists() else rd / "reference_sample.csv"
    return p.read_bytes()


def check_progress(rd: Path) -> tuple[int, int]:
    """(points checked, points in the sample)."""
    from fieldcheck import checked, load_sheet

    sheet = load_sheet(rd)
    return (0, 0) if sheet is None else (int(checked(sheet).sum()), len(sheet))


# ----------------------------------------------------------------------------- PDF report
def _label(name: str) -> str:
    parts = name.split("_")
    demo = parts[0] == "demo"
    return " ".join(w.capitalize() for w in parts[1 if demo else 0:]) + (" (demo)" if demo else "")


def pdf_report(rd: Path, season_name: str | None) -> bytes:
    """One A4 page: headline, key figures, crop map, acres by crop and field-check status."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    meta, cfg = _json(rd / "s2_meta.json"), _json(rd / "config_used.json")
    g = gpd.read_file(rd / "fields.gpkg")
    seasons = _seasons(rd)
    S = next((s for s in seasons if s["name"] == season_name), None) or (seasons[-1] if seasons else None)
    if S is not None:
        p = _crop_table(rd, S)
        g = g.merge(p[["field_id", "class"]], on="field_id", how="left")
        colors = {**CROP_COLORS, **STATUS_COLORS}
        what = S["name"]
    else:
        fc = gpd.read_file(rd / "fields_crop.gpkg", ignore_geometry=True)[["field_id", "cluster"]]
        g = g.merge(fc, on="field_id", how="left")
        g["class"] = g.cluster.fillna(-1).astype(int).map(lambda i: f"Group {LETTERS[i]}" if i >= 0 else "Unassigned")
        colors = {f"Group {LETTERS[i]}": group_color(i) for i in range(len(LETTERS))}
        what = "Growth-pattern groups (crop types not run)"
    g["class"] = g["class"].fillna("Unassigned")
    by = g.groupby("class").agg(acres=("acres", "sum"), fields=("field_id", "size"))
    crops = by[by.index.isin(list(CROP_COLORS))].sort_values("acres", ascending=False)
    rest = by[~by.index.isin(list(CROP_COLORS))].sort_values("acres", ascending=False)
    by = pd.concat([crops, rest])
    total = float(g.acres.sum())

    ink, muted = TOKENS["ink"], TOKENS["muted"]
    fig = Figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.955, f"{_label(rd.name)}  ·  {what}", fontsize=17, fontweight="bold", color=ink)
    newest = meta.get("dates", ["–"])[-1]
    fig.text(0.06, 0.935, f"CropAcre crop acreage report · generated {date.today():%d %b %Y} · newest satellite "
                          f"image {pd.Timestamp(newest):%d %b %Y}" if newest != "–" else "CropAcre crop acreage report",
             fontsize=9, color=muted)
    lead = crops.index[0] if len(crops) else by.index[0]
    fig.text(0.06, 0.905, f"{lead} leads with {by.acres[lead]:,.0f} of {total:,.0f} acres of mapped cropland.",
             fontsize=12, color=ink)

    local = (S or {}).get("model", {}).get("local") or {}
    kpis = [("Cropland", f"{total:,.0f} acres"), ("Fields", f"{len(g):,}"),
            ("Crops found" if S else "Groups", f"{len(crops) if S else len(by)}")]
    if local:
        kpis.append((f"Right on surveyed {local['district']} fields", f"{local['overall_accuracy']:.0%}"))
    for i, (k, v) in enumerate(kpis):
        x = 0.06 + i * 0.225
        fig.text(x, 0.872, k, fontsize=8.5, color=muted)
        fig.text(x, 0.85, v, fontsize=14, fontweight="bold", color=ink)

    ax = fig.add_axes([0.06, 0.42, 0.52, 0.37])
    g.plot(ax=ax, color=[colors.get(c, UNASSIGNED) for c in g["class"]], edgecolor="white", linewidth=0.15)
    ax.set_axis_off()
    ax.set_title("Fields by crop" if S else "Fields by growth group", loc="left", fontsize=10, color=ink)
    ax.legend(handles=[Patch(color=colors.get(c, UNASSIGNED), label=c) for c in by.index], loc="upper left",
              bbox_to_anchor=(0, -0.01), ncol=3, fontsize=7.5, frameon=False)

    bx = fig.add_axes([0.80, 0.50, 0.15, 0.28])
    order = list(by.index)[::-1]
    bx.barh(order, by.acres[order], color=[colors.get(c, OTHER_COLOR) for c in order], height=0.6)
    for y_, v in enumerate(by.acres[order]):
        bx.text(v, y_, f" {v:,.0f}", va="center", fontsize=8, color=ink)
    bx.set_title("Acres", loc="left", fontsize=10, color=ink)
    bx.tick_params(axis="y", labelsize=8, length=0, colors=ink)
    bx.set_xticks([])
    for sp in bx.spines.values():
        sp.set_visible(False)
    bx.set_xlim(0, float(by.acres.max()) * 1.35)

    prec = {r["crop"]: r["precision"] for r in (local.get("per_class") or [])}
    rows = [[c, f"{r.acres:,.0f}", f"{int(r.fields):,}", f"{r.acres / total:.0%}",
             f"{prec[c]:.0%}" if c in prec else "–"] for c, r in by.iterrows()]
    tx = fig.add_axes([0.06, 0.15, 0.88, 0.22])
    tx.set_axis_off()
    t = tx.table(cellText=rows, colLabels=["Class", "Acres (map count)", "Fields", "Share",
                                            "Right when mapped*"], loc="upper left", cellLoc="left",
                 colLoc="left", colWidths=[0.3, 0.2, 0.14, 0.14, 0.22])
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.35)
    for (r_, _), cell in t.get_celld().items():
        cell.set_edgecolor(TOKENS["border"])
        if r_ == 0:
            cell.set_facecolor(TOKENS["surface-alt"])
            cell.set_text_props(fontweight="bold", color=ink)

    done, n = check_progress(rd)
    status = (f"Field check: {done} of {n} sample points checked on the ground. " if n else
              "Field check: no sample drawn yet. ")
    status += ("Acres above are map counts: they become final, with a 95 % confidence range, once the field "
               "check is complete (Olofsson et al. 2014)." if done < n or not n else
               "All points checked: see the dashboard's Acreage & supply page for corrected acres.")
    import textwrap
    fig.text(0.06, 0.12, "\n".join(textwrap.wrap(status, 110)), fontsize=8.5, color=ink, va="top")
    if local:
        fig.text(0.06, 0.085, f"* Share of surveyed {local['district']} fields mapped as the crop that really were "
                             "(model trained without that district).", fontsize=7.5, color=muted)
    fig.text(0.06, 0.035, f"Sentinel-2, {meta.get('start', '')} to {meta.get('end', '')}. FYP CS-05, Namal "
                          "University, for VGreen. Real data only; nothing simulated.", fontsize=7.5, color=muted)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    return buf.getvalue()
