"""Module 3c - Supply signal: when and how much of the target crop is coming.

Proposal stage 5: combine the error-adjusted acreage with VGreen's crop calendar.
Yield forecasting is explicitly OUT of scope (proposal sec. 2.3), so yield per
acre is an input range supplied by VGreen, never predicted here.

Timing: each target-crop field's observed green-up date (start of season, SOS,
from its own NDVI profile - Module 2) + VGreen's emergence-to-harvest duration
range gives that field's expected harvest window. Spreading each field's
(probability-weighted) area uniformly over its window and summing gives a
weekly harvest-availability curve; it is then scaled so the season total equals
the error-adjusted acreage, with low/high curves from the 95 % CI and the
yield range.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def harvest_curve(fields: pd.DataFrame, season_start: str, days_min: int, days_max: int,
                  weight_col: str = "acres", sos_col: str = "NDVI_sos_day", freq: str = "W-MON") -> pd.DataFrame:
    """fields: target-crop fields with acres (or probability-weighted acres) and SOS day offset."""
    start = pd.Timestamp(season_start)
    rows = []
    for _, f in fields.iterrows():
        if not np.isfinite(f.get(sos_col, np.nan)):
            continue
        w0 = start + pd.Timedelta(days=float(f[sos_col]) + days_min)
        w1 = start + pd.Timedelta(days=float(f[sos_col]) + days_max)
        days = pd.date_range(w0.normalize(), w1.normalize(), freq="D")
        if len(days) == 0:
            continue
        rows.append(pd.DataFrame({"date": days, "acres": f[weight_col] / len(days)}))
    if not rows:
        return pd.DataFrame(columns=["week", "acres_share"])
    d = pd.concat(rows)
    wk = d.groupby(pd.Grouper(key="date", freq=freq))["acres"].sum().reset_index()
    wk.columns = ["week", "acres_mapped"]
    wk["acres_share"] = wk["acres_mapped"] / wk["acres_mapped"].sum()
    return wk


def supply_projection(curve: pd.DataFrame, area_adj_acres: float, area_ci_low: float, area_ci_high: float,
                      yield_low: float, yield_high: float) -> tuple[pd.DataFrame, dict]:
    c = curve.copy()
    c["harvest_acres"] = c["acres_share"] * area_adj_acres
    c["supply_low"] = c["acres_share"] * area_ci_low * yield_low
    c["supply_mid"] = c["acres_share"] * area_adj_acres * (yield_low + yield_high) / 2
    c["supply_high"] = c["acres_share"] * area_ci_high * yield_high
    totals = dict(
        area_acres=area_adj_acres, area_ci=(area_ci_low, area_ci_high),
        supply_low=area_ci_low * yield_low, supply_mid=area_adj_acres * (yield_low + yield_high) / 2,
        supply_high=area_ci_high * yield_high,
        peak_week=str(c.loc[c["acres_share"].idxmax(), "week"].date()) if len(c) else None,
    )
    return c, totals
