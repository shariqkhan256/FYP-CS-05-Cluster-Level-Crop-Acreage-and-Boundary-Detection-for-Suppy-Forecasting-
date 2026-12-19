"""Spectral indices for Sentinel-2, including red-edge chlorophyll indices.

Why chlorophyll / red-edge indices (see docs/research/RESEARCH_ANALYSIS.md, section 4):
NDVI uses red + NIR only and saturates at medium-to-high canopy chlorophyll / LAI,
so two dense, green crops can look identical in NDVI. Sentinel-2 has three
red-edge bands (B05 705 nm, B06 740 nm, B07 783 nm) on the steep part of the
vegetation reflectance curve whose position/slope is governed by chlorophyll
content; indices built on them keep sensitivity where NDVI saturates
(Gitelson et al. 2003; Clevers & Gitelson 2013; Frampton et al. 2013).
Published crop-type studies report a few-point overall-accuracy gain from adding
red-edge features (e.g. +3.06 % OA in an oasis study with tomato; REIP the top
predictor for potato), so they are offered as candidate features and their real
value for VGreen's crop is measured by the ablation in cropacre.crop.classify.

Band names follow Sentinel-2 MSI: B02 blue, B03 green, B04 red, B05/B06/B07
red-edge 1-3, B08 NIR (broad), B8A NIR (narrow), B11/B12 SWIR.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out = np.where(np.abs(b) < EPS, np.nan, out)
    return out


def _nd(a, b):
    return _div(a - b, a + b)


# name -> (function(bands) -> array, description, group, reference)
INDEX_DEFS = {
    "NDVI": (lambda r: _nd(r["B08"], r["B04"]),
             "Normalized Difference Vegetation Index", "broadband", "Rouse et al. 1974"),
    "EVI": (lambda r: 2.5 * _div(r["B08"] - r["B04"], r["B08"] + 6 * r["B04"] - 7.5 * r["B02"] + 1),
            "Enhanced Vegetation Index", "broadband", "Huete et al. 2002"),
    "GNDVI": (lambda r: _nd(r["B08"], r["B03"]),
              "Green NDVI (chlorophyll-sensitive)", "chlorophyll", "Gitelson et al. 1996"),
    "NDRE": (lambda r: _nd(r["B8A"], r["B05"]),
             "Normalized Difference Red-Edge (B8A,B05)", "chlorophyll", "Barnes et al. 2000"),
    "CIre": (lambda r: _div(r["B07"], r["B05"]) - 1,
             "Red-edge Chlorophyll Index (B07/B05 - 1)", "chlorophyll",
             "Gitelson et al. 2003; Clevers & Gitelson 2013"),
    "CIgreen": (lambda r: _div(r["B07"], r["B03"]) - 1,
                "Green Chlorophyll Index (B07/B03 - 1)", "chlorophyll",
                "Gitelson et al. 2003; Clevers & Gitelson 2013"),
    "MTCI": (lambda r: _div(r["B06"] - r["B05"], r["B05"] - r["B04"]),
             "MERIS Terrestrial Chlorophyll Index (S2 adaptation)", "chlorophyll", "Dash & Curran 2004"),
    "S2REP": (lambda r: 705 + 35 * _div((r["B04"] + r["B07"]) / 2 - r["B05"], r["B06"] - r["B05"]),
              "Sentinel-2 Red-Edge Position (nm)", "chlorophyll", "Frampton et al. 2013"),
    "IRECI": (lambda r: _div(r["B07"] - r["B04"], _div(r["B05"], r["B06"])),
              "Inverted Red-Edge Chlorophyll Index", "chlorophyll", "Frampton et al. 2013"),
    "MCARI": (lambda r: ((r["B05"] - r["B04"]) - 0.2 * (r["B05"] - r["B03"])) * _div(r["B05"], r["B04"]),
              "Modified Chlorophyll Absorption in Reflectance Index", "chlorophyll", "Daughtry et al. 2000"),
    "NDMI": (lambda r: _nd(r["B08"], r["B11"]),
             "Normalized Difference Moisture Index (canopy water)", "moisture", "Gao 1996"),
}

# physically plausible ranges -> values outside are treated as noise (NaN)
VALID_RANGE = {
    "NDVI": (-1, 1), "EVI": (-1, 2.5), "GNDVI": (-1, 1), "NDRE": (-1, 1),
    "CIre": (-1, 15), "CIgreen": (-1, 30), "MTCI": (-5, 15), "S2REP": (690, 760),
    "IRECI": (-1, 5), "MCARI": (-1, 2), "NDMI": (-1, 1),
}

BROADBAND = [k for k, v in INDEX_DEFS.items() if v[2] == "broadband"]
CHLOROPHYLL = [k for k, v in INDEX_DEFS.items() if v[2] == "chlorophyll"]
MOISTURE = [k for k, v in INDEX_DEFS.items() if v[2] == "moisture"]


def compute_indices(refl: dict[str, np.ndarray], names=None) -> dict[str, np.ndarray]:
    """refl: band -> reflectance array (any shape, NaN = missing)."""
    names = names or list(INDEX_DEFS)
    out = {}
    for n in names:
        a = INDEX_DEFS[n][0](refl).astype(np.float32)
        lo, hi = VALID_RANGE[n]
        a[(a < lo) | (a > hi)] = np.nan
        out[n] = a
    return out


def index_table():
    """Rows (name, description, group, reference) for the dashboard / report."""
    return [(k, v[1], v[2], v[3]) for k, v in INDEX_DEFS.items()]
