"""Monthly Sentinel-2 median composites for crop-type classification.

The crop-type model (``cropacre.crop.croptype``) is trained on the Pakistan field
survey of Ali et al. (2026, Zenodo 10.5281/zenodo.22806699). Its features were made in
Google Earth Engine from ``COPERNICUS/S2_SR_HARMONIZED`` as follows (their
``pipeline/gee_extract.py``):

  * every scene in a calendar month with CLOUDY_PIXEL_PERCENTAGE < 70,
  * pixels masked to SCL classes 4/5/6/7 (no buffer),
  * 10 bands B2..B12 in DN (= reflectance x 10 000, BOA offset removed),
  * NDVI, EVI, NDWI(B8,B11), SAVI computed per scene *on the DN values*
    (so EVI's "+1" and SAVI's "+0.5" are negligible - kept identical here),
  * per-band / per-index median over the month,
  * per-field mean and standard deviation at 10 m (nearest-neighbour resampling).

This module reproduces that recipe from the Element84 Earth Search STAC (same L2A
product, COG assets), so features of our fields are on the same scale as the
training data. Differences that remain are documented in
docs/research/CROP_IDENTIFICATION.md (cloud filter uses the scene-level eo:cloud_cover;
STAC processing baseline mix).
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta
from rasterio.enums import Resampling

from .sentinel2 import (
    SCL_CLEAR,
    Grid,
    _aoi_inside_item,
    _band_scale,
    _offset_applied_empirically,
    read_to_grid,
    search_items,
    with_retries,
)

# training-data channel order (Ali et al. 2026 config.py: SPECTRAL_BANDS + INDEX_NAMES)
BANDS10 = {
    "B2": "blue", "B3": "green", "B4": "red", "B5": "rededge1", "B6": "rededge2",
    "B7": "rededge3", "B8": "nir", "B8A": "nir08", "B11": "swir16", "B12": "swir22",
}
SPECTRAL = list(BANDS10)
INDICES = ["NDVI", "EVI", "NDWI", "SAVI"]
VARIABLES = SPECTRAL + INDICES  # 14
IDX_NDVI = VARIABLES.index("NDVI")


def month_windows(start: str, end: str) -> list[tuple[str, str, str]]:
    """[(first_day, first_day_of_next_month, 'YYYY_MM'), ...] for every month touching [start, end]."""
    cur = date.fromisoformat(start).replace(day=1)
    last = date.fromisoformat(end)
    out = []
    while cur <= last:
        nxt = cur + relativedelta(months=1)
        out.append((cur.isoformat(), nxt.isoformat(), cur.strftime("%Y_%m")))
        cur = nxt
    return out


def scene_indices(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Indices exactly as in the training extraction (DN-scale inputs)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        nir, red, blue, swir = b["B8"], b["B4"], b["B2"], b["B11"]
        return {
            "NDVI": (nir - red) / (nir + red),
            "EVI": 2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1)),
            "NDWI": (nir - swir) / (nir + swir),
            "SAVI": ((nir - red) / (nir + red + 0.5)) * 1.5,
        }


def monthly_composites(bbox, grid: Grid, start: str, end: str, max_scene_cloud: float = 70.0,
                       min_clear_fraction: float = 0.02, workers: int = 6, log=print, cache_dir=None) -> dict:
    """Median composite per calendar month in [start, end].

    Returns dict(data=float32[M, 14, H, W] (NaN = no clear observation that month),
    n_obs=uint8[M, H, W], months=['2025_10', ...], scenes={month: [dates]}).
    """
    months = month_windows(start, end)
    items = search_items(bbox, months[0][0], (date.fromisoformat(months[-1][1]) - relativedelta(days=1)).isoformat(),
                         max_scene_cloud)
    by_date: dict[str, object] = {}
    for it in sorted(items, key=lambda it: (not _aoi_inside_item(it, bbox), it.properties.get("eo:cloud_cover", 100))):
        by_date.setdefault(it.datetime.strftime("%Y-%m-%d"), it)
    log(f"composites: {len(items)} scenes (cloud < {max_scene_cloud}%) on {len(by_date)} days, "
        f"{months[0][2]}..{months[-1][2]}")

    def _band(url):
        if cache_dir is None:
            return with_retries(read_to_grid, url, grid, Resampling.nearest)
        import hashlib
        from pathlib import Path
        from uuid import uuid4

        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(repr((url, grid, "nearest")).encode()).hexdigest()
        dest = root / (key + ".npy")
        if dest.exists():
            return np.load(dest, allow_pickle=False)
        arr = with_retries(read_to_grid, url, grid, Resampling.nearest)
        tmp = root / (uuid4().hex + ".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(dest)
        return arr

    def _scl(d):
        scl = _band(by_date[d].assets["scl"].href)
        return scl if (scl > 0).mean() >= 0.99 else None

    M = len(months)
    data = np.full((M, len(VARIABLES), grid.height, grid.width), np.nan, np.float32)
    n_obs = np.zeros((M, grid.height, grid.width), np.uint8)
    used: dict[str, list[str]] = {}
    t0 = time.time()
    for m, (ms, me, label) in enumerate(months):
        days = [d for d in sorted(by_date) if ms <= d < me]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scls = dict(zip(days, pool.map(_scl, days)))
        keep = [d for d in days if scls[d] is not None and np.isin(scls[d], SCL_CLEAR).mean() >= min_clear_fraction]
        used[label] = keep
        if not keep:
            log(f"  {label}: no usable scene")
            continue
        tasks = [(d, b) for d in keep for b in SPECTRAL]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            raw = dict(zip(tasks, pool.map(
                lambda t: _band(by_date[t[0]].assets[BANDS10[t[1]]].href), tasks)))
        stack = np.full((len(keep), len(VARIABLES), grid.height, grid.width), np.nan, np.float32)
        for i, d in enumerate(keep):
            it = by_date[d]
            clear = np.isin(scls[d], SCL_CLEAR)
            emp = _offset_applied_empirically(raw[(d, "B4")], clear, it.properties.get("earthsearch:boa_offset_applied"))
            b = {}
            for bn in SPECTRAL:
                a = raw[(d, bn)]
                scale, offset = _band_scale(it, BANDS10[bn], offset_already_in_dn=emp)
                v = (a.astype(np.float32) * scale + offset) * 10000.0
                v[(a == 0) | ~clear] = np.nan
                b[bn] = v
            b.update(scene_indices(b))
            for j, k in enumerate(VARIABLES):
                stack[i, j] = b[k]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            data[m] = np.nanmedian(stack, axis=0)
        n_obs[m] = np.isfinite(stack[:, 0]).sum(0)
        log(f"  {label}: {len(keep)}/{len(days)} scenes, median clear obs/pixel "
            f"{int(np.median(n_obs[m]))} ({time.time() - t0:.0f} s)")
    return dict(data=data, n_obs=n_obs, months=[m[2] for m in months], scenes=used)


def field_stats(labels10: np.ndarray, data: np.ndarray, field_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-field mean and std over valid pixels.

    labels10: int[H, W] field id per 10 m pixel (0 = none); data: [M, V, H, W].
    Returns X float32[N, M, 2V] in training layout (V means then V stds) and
    valid-pixel counts int[N, M].
    """
    M, V = data.shape[:2]
    flat = labels10.ravel()
    n = int(max(flat.max(), field_ids.max())) + 1
    X = np.full((len(field_ids), M, 2 * V), np.nan, np.float32)
    counts = np.zeros((len(field_ids), M), np.int32)
    for m in range(M):
        valid = np.isfinite(data[m, 0]).ravel() & (flat > 0)
        lab = flat[valid]
        c = np.bincount(lab, minlength=n).astype(np.float64)
        counts[:, m] = c[field_ids]
        for v in range(V):
            x = data[m, v].ravel()[valid].astype(np.float64)
            ok = np.isfinite(x)
            cc = np.bincount(lab[ok], minlength=n)
            s = np.bincount(lab[ok], weights=x[ok], minlength=n)
            s2 = np.bincount(lab[ok], weights=x[ok] ** 2, minlength=n)
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = np.where(cc > 0, s / cc, np.nan)
                var = np.where(cc > 1, (s2 - cc * mu ** 2) / np.maximum(cc - 1, 1), np.nan)
            X[:, m, v] = mu[field_ids]
            X[:, m, V + v] = np.sqrt(np.clip(var, 0, None))[field_ids]
    return X, counts
