"""Open, login-free auxiliary layers read straight into the run grid.

1. Fields of The World (FTW) Global Data, 2nd edition  (CC-BY family, Source Cooperative)
   2.5 m field / boundary probability COGs produced by a U-Net trained on the
   FTW benchmark (24 countries). Band 1 = field, band 2 = boundary, prob = DN/255.
   https://data.source.coop/ftw/global-data-2e/
   CAVEAT (measured in this project): over Pakistani Punjab the 2025 field
   probability stays far below the 0.5 default threshold (max 0.27 in the
   Mianwali demo AOI; tile-level field_frac ~ 0 for Faisalabad/Kasur/Sargodha
   tiles). Pakistan is not in the FTW training set, so we use only the
   *boundary* channel as a relative edge cue, never FTW polygons as-is.

2. AlphaEarth Foundations Satellite Embedding V1 (Google / Google DeepMind, CC-BY-4.0)
   Annual 64-dimensional embeddings at 10 m summarising the year's
   Sentinel-1/2 + Landsat (+ more) time series. int8, nodata -128,
   de-quantised as (q/127.5)^2 * sign(q).
   https://source.coop/tge-labs/aef
   "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from .sentinel2 import GDAL_ENV, Grid, with_retries

CACHE = Path("data_cache")
FTW_INDEX_URL = "https://data.source.coop/ftw/global-data-2e/index/raster.parquet"
AEF_INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
S3_PREFIX = "s3://us-west-2.opendata.source.coop/"
# Direct, anonymous path-style S3 access to the bucket behind Source Cooperative. Measured from
# Pakistan (Dec 2026): data.source.coop proxy ~35 KB/s vs direct S3 ~150 KB/s per connection.
HTTPS_PREFIX = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"


def _cached(url: str, name: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    p = CACHE / name
    if not p.exists():
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (cropacre FYP prototype)"}, timeout=300)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def _grid_lonlat_bounds(grid: Grid):
    t = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    x0, y0, x1, y1 = grid.bounds
    xs, ys = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    return min(xs), min(ys), max(xs), max(ys)


def _read_multiband_to_grid(href, grid: Grid, bands, resampling, src_nodata=None, fill=0, dtype=None):
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            kw = dict(crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
                      resampling=resampling)
            if src_nodata is not None:
                kw.update(src_nodata=src_nodata, nodata=src_nodata)
            with WarpedVRT(src, **kw) as vrt:
                return vrt.read(bands, out_dtype=dtype)


# ----------------------------------------------------------------------------- FTW
def ftw_probabilities(grid: Grid, year: int = 2025) -> dict | None:
    """Return dict(field=float32[H,W], boundary=float32[H,W]) in [0,1] or None if no tile."""
    import pyarrow.parquet as pq

    idx = pq.read_table(_cached(FTW_INDEX_URL, "ftw_raster_index.parquet"),
                        columns=["year", "tile_key", "href", "xmin", "ymin", "xmax", "ymax"]).to_pandas()
    lo0, la0, lo1, la1 = _grid_lonlat_bounds(grid)
    sel = idx[(idx.year == year) & (idx.xmax > lo0) & (idx.xmin < lo1) & (idx.ymax > la0) & (idx.ymin < la1)]
    if sel.empty:
        return None
    field = np.zeros((grid.height, grid.width), np.float32)
    boundary = np.zeros_like(field)
    for href in sel.href:
        href = href.replace("https://data.source.coop/", HTTPS_PREFIX)
        a = with_retries(_read_multiband_to_grid, href, grid, [1, 2], Resampling.average).astype(np.float32) / 255.0
        field = np.maximum(field, a[0])
        boundary = np.maximum(boundary, a[1])
    return dict(field=field, boundary=boundary, tiles=list(sel.tile_key), year=year)


# ----------------------------------------------------------------------------- AEF
def aef_embeddings(grid: Grid, year: int) -> np.ndarray | None:
    """float32 [64,H,W] de-quantised AlphaEarth embeddings (NaN = nodata) or None."""
    import pyarrow.parquet as pq

    idx = pq.read_table(_cached(AEF_INDEX_URL, "aef_index.parquet"),
                        columns=["path", "year", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]
                        ).to_pandas()
    lo0, la0, lo1, la1 = _grid_lonlat_bounds(grid)
    sel = idx[(idx.year == year) & (idx.wgs84_east > lo0) & (idx.wgs84_west < lo1)
              & (idx.wgs84_north > la0) & (idx.wgs84_south < la1)]
    if sel.empty:
        return None
    out = np.full((64, grid.height, grid.width), np.nan, np.float32)
    for path in sel.path:
        href = path.replace(S3_PREFIX, HTTPS_PREFIX)
        # The COGs are band-interleaved (1024^2 blocks) and stored south-up, so one 64-band
        # warped read issues ~256 sequential range requests. Reading bands in parallel with
        # direct windows is ~10x faster.
        with ThreadPoolExecutor(max_workers=8) as pool:
            bands = list(pool.map(lambda b: with_retries(_aef_band, href, b, grid), range(1, 65)))
        q = np.stack(bands)
        valid = q[0] != -128
        deq = (q.astype(np.float32) / 127.5) ** 2 * np.sign(q)
        out[:, valid] = deq[:, valid]
    return out


def _aef_band(href: str, band: int, grid: Grid) -> np.ndarray:
    from rasterio.windows import Window

    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            t = src.transform
            x0, y0, x1, y1 = grid.bounds
            same = (src.crs and src.crs.to_string() == grid.crs and abs(t.a - grid.resolution) < 1e-6
                    and abs(abs(t.e) - grid.resolution) < 1e-6)
            if same:
                col = (x0 - t.c) / t.a
                row = (y0 - t.f) / t.e if t.e > 0 else (y1 - t.f) / t.e
                if (col >= 0 and row >= 0 and col + grid.width <= src.width and row + grid.height <= src.height
                        and float(col).is_integer() and float(row).is_integer()):
                    a = src.read(band, window=Window(int(col), int(row), grid.width, grid.height)).astype(np.int16)
                    return np.flipud(a) if t.e > 0 else a
    a = _read_multiband_to_grid(href, grid, [band], Resampling.nearest, src_nodata=-128, dtype="int16")[0]
    return a


def available_aef_years() -> list[int]:
    import pyarrow.parquet as pq

    idx = pq.read_table(_cached(AEF_INDEX_URL, "aef_index.parquet"), columns=["year"]).to_pandas()
    return sorted(idx.year.unique().tolist())
