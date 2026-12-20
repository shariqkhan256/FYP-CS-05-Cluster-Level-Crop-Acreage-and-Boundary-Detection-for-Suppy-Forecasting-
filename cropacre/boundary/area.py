"""Module 1b - Field area in acres, cross-checked three independent ways.

Supervisor meeting 04 asked that raster-derived areas be cross-checked so that
the reported acres are the real acres. Every field area is computed by:

  1. geodesic   - exact area on the WGS84 ellipsoid (pyproj.Geod, Karney 2013).
                  This is the reference value.
  2. utm_planar - shoelace area in the UTM projection. UTM is conformal, not
                  equal-area: the point scale factor k (0.9996 on the central
                  meridian, > 1 away from it) inflates areas by ~k^2.
  3. raster     - number of native 10 m Sentinel-2 pixels assigned to the field
                  x 100 m^2 (the classic "pixel counting" measurement). Differs
                  from the polygon area by discretisation at sensor resolution,
                  which grows as fields get smaller.

The report gives each pair's relative difference so systematic errors are
visible (e.g. the UTM distortion is a predictable ~0.1 % far from the central
meridian; raster vs polygon error shrinks as fields get larger).
If VGreen provides surveyed field areas, `compare_with_reference` adds the
error against those.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Geod

from .. import units

GEOD = Geod(ellps="WGS84")


def geodesic_area_m2(geom_wgs84) -> float:
    area, _ = GEOD.geometry_area_perimeter(geom_wgs84)
    return abs(area)


def utm_scale_factor(gdf_utm: gpd.GeoDataFrame) -> np.ndarray:
    """Point scale factor k at each centroid (Transverse Mercator, Snyder 1987 eq. 8-11, first terms)."""
    crs = CRS.from_user_input(gdf_utm.crs)
    k0 = 0.9996
    lon0 = None
    for p in crs.coordinate_operation.params:
        if "longitude of natural origin" in p.name.lower():
            lon0 = p.value
    cen = gdf_utm.geometry.centroid.to_crs(4326)
    lat = np.radians(cen.y.values)
    dl = np.radians(cen.x.values - (lon0 if lon0 is not None else 0.0))
    e2 = 0.00669438
    ep2 = e2 / (1 - e2)
    C = ep2 * np.cos(lat) ** 2
    A = dl * np.cos(lat)
    return k0 * (1 + (1 + C) * A ** 2 / 2)


def add_area_columns(fields: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Adds area_m2_utm, area_m2_geodesic, acres, hectares, kanal and cross-check % differences."""
    f = fields.copy()
    f["area_m2_utm"] = f.geometry.area
    wgs = f.geometry.to_crs(4326)
    f["area_m2_geodesic"] = [geodesic_area_m2(g) for g in wgs]
    f["acres"] = units.m2_to_acres(f["area_m2_geodesic"])
    f["hectares"] = units.m2_to_hectares(f["area_m2_geodesic"])
    f["kanal"] = units.m2_to_kanal(f["area_m2_geodesic"])
    f["utm_vs_geodesic_pct"] = 100 * (f["area_m2_utm"] / f["area_m2_geodesic"] - 1)
    f["utm_k2_expected_pct"] = 100 * (utm_scale_factor(f) ** 2 - 1)
    if "area_m2_raster" in f:
        f["raster_vs_geodesic_pct"] = 100 * (f["area_m2_raster"] / f["area_m2_geodesic"] - 1)
    return f


def area_crosscheck_summary(fields: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    tot = {k: fields[k].sum() for k in ("area_m2_geodesic", "area_m2_utm") if k in fields}
    if "area_m2_raster" in fields:
        tot["area_m2_raster"] = fields["area_m2_raster"].sum()
    ref = tot["area_m2_geodesic"]
    for k, v in tot.items():
        rows.append(dict(method=k.replace("area_m2_", ""), total_m2=v, total_acres=units.m2_to_acres(v),
                         diff_vs_geodesic_pct=100 * (v / ref - 1)))
    df = pd.DataFrame(rows)
    # The fields tile the cropland mask, which is decided at the native 10 m, so the raster
    # *total* equals the polygon total by construction; only the per-field split is an
    # independent check. Say so, so the total row is not mistaken for validation.
    df["note"] = df["method"].map({
        "geodesic": "reference (ellipsoidal)",
        "utm": "planar; differs by UTM scale factor k^2",
        "raster": "total fixed by 10 m cropland mask - compare per field",
    }).fillna("")
    per_field = {
        "utm_vs_geodesic_pct": fields["utm_vs_geodesic_pct"],
        "raster_vs_geodesic_pct": fields.get("raster_vs_geodesic_pct"),
    }
    stats = {k: (float(np.mean(np.abs(v))), float(np.percentile(np.abs(v), 95)))
             for k, v in per_field.items() if v is not None}
    df.attrs["per_field_abs_mean_p95_pct"] = stats
    return df


def compare_with_reference(fields: gpd.GeoDataFrame, reference: gpd.GeoDataFrame,
                           ref_area_col: str | None = None) -> pd.DataFrame:
    """Match each reference polygon (e.g. VGreen-measured plot) to the predicted field with the
    largest overlap and report area error. If ref_area_col (acres) is given it is used as truth,
    otherwise the reference polygon's geodesic area."""
    ref = reference.to_crs(fields.crs).reset_index(drop=True)
    rows = []
    sidx = fields.sindex
    for i, r in ref.iterrows():
        cand = fields.iloc[sidx.query(r.geometry, predicate="intersects")]
        truth_ac = (r[ref_area_col] if ref_area_col else
                    units.m2_to_acres(geodesic_area_m2(gpd.GeoSeries([r.geometry], crs=ref.crs).to_crs(4326).iloc[0])))
        if cand.empty:
            rows.append(dict(ref_index=i, truth_acres=truth_ac, pred_acres=np.nan, field_id=None, error_pct=np.nan))
            continue
        ov = cand.geometry.intersection(r.geometry).area
        best = cand.loc[ov.idxmax()]
        rows.append(dict(ref_index=i, truth_acres=truth_ac, pred_acres=best["acres"], field_id=best["field_id"],
                         error_pct=100 * (best["acres"] / truth_ac - 1)))
    return pd.DataFrame(rows)
