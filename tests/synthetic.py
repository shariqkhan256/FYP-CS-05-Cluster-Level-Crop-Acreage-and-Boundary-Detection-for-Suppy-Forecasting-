"""Synthetic Sentinel-2-like scenes with KNOWN field boundaries and crops - for unit tests only.

Nothing here is used as evidence about real crops; it only checks that the code
recovers what was put in. Reflectances follow a simple physically-shaped model:
NDVI drives red/NIR, and a separate chlorophyll factor `c` changes red-edge
band B05 (more chlorophyll -> deeper/wider red absorption -> lower B05) without
changing NDVI, so two crops can share an NDVI profile but differ in CIre.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import rasterio

from cropacre.data.sentinel2 import BAND_ORDER, Grid

CROPS = {
    # name: (peak day of year offset, peak NDVI, chlorophyll factor at peak)
    "crop_a": (90, 0.85, 1.0),
    "crop_b": (90, 0.85, 0.2),   # same NDVI as crop_a, lower chlorophyll -> separable only by red-edge
    "crop_c": (200, 0.75, 0.6),
}


def make_scene(size=200, n_dates=36, seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    # partition into rectangular fields along random cut lines
    xs = [0]
    while xs[-1] < size:
        xs.append(min(size, xs[-1] + int(rng.integers(8, 22))))
    ys = [0]
    while ys[-1] < size:
        ys.append(min(size, ys[-1] + int(rng.integers(8, 22))))
    truth = np.zeros((size, size), np.int32)
    crop_of, sow = {}, {}
    fid = 0
    names = list(CROPS)
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            fid += 1
            truth[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = fid
            crop_of[fid] = names[rng.integers(0, len(names))] if rng.random() > 0.08 else "fallow"
            sow[fid] = int(rng.integers(-20, 21))
    start = date(2025, 1, 1)
    days = np.linspace(0, 360, n_dates).astype(int)
    dates = [(start + timedelta(days=int(d))).isoformat() for d in days]
    cube = np.zeros((n_dates, len(BAND_ORDER), size, size), np.uint16)
    ndvi_f = np.zeros((n_dates, fid + 1))
    chl_f = np.zeros((n_dates, fid + 1))
    for f in range(1, fid + 1):
        c = crop_of[f]
        if c == "fallow":
            ndvi_f[:, f] = 0.15
            continue
        peak, nmax, cmax = CROPS[c]
        g = np.exp(-0.5 * ((days - peak - sow[f]) / 30.0) ** 2)
        ndvi_f[:, f] = 0.15 + (nmax - 0.15) * g
        chl_f[:, f] = cmax * g
    for t in range(n_dates):
        n = ndvi_f[t][truth] + rng.normal(0, noise, truth.shape)
        ch = chl_f[t][truth]
        n = np.clip(n, 0.05, 0.92)
        red = np.clip(0.09 - 0.07 * n, 0.015, None)
        nir = red * (1 + n) / (1 - n)
        b = {
            "B02": red * 0.8, "B03": 0.05 + 0.03 * (1 - n), "B04": red,
            "B05": red + (nir - red) * (0.30 - 0.15 * ch), "B06": red + (nir - red) * 0.7,
            "B07": nir * 0.97, "B08": nir, "B8A": nir * 0.98, "B11": 0.25 - 0.1 * n,
        }
        for i, name in enumerate(BAND_ORDER):
            cube[t, i] = np.clip(np.round(b[name] * 10000), 1, 65535).astype(np.uint16)
    grid = Grid("EPSG:32642", rasterio.Affine(10, 0, 730000, 0, -10, 3620000), size, size)
    return dict(cube=cube, dates=dates, grid=grid, truth=truth, crop_of=crop_of)
