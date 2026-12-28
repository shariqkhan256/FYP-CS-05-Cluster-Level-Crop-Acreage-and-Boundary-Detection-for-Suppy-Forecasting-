"""Stage 1 - Sentinel-2 L2A ingestion and pre-processing.

Source: Element84 Earth Search STAC (AWS open data, Cloud-Optimized GeoTIFFs, no
login). Every band is read straight into one common UTM grid with GDAL's warper
(20 m red-edge/SWIR bands are bilinearly resampled to the 10 m grid), so the
time series is co-registered by construction.

Cloud / shadow screening uses the Sen2Cor Scene Classification Layer (SCL).
A date is kept only if the AOI is at least `min_clear_fraction` clear; the
remaining cloudy pixels are set to nodata (0) and later treated as missing.

Reflectance: DN / 10000. Earth Search items with
`earthsearch:boa_offset_applied = True` already have the processing-baseline
>= 04.00 offset (-1000 DN) applied, so it must NOT be applied again (verified
empirically on Indus river water: NIR DN ~ 280 -> 0.028 reflectance).
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy import ndimage

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

# band code -> Earth Search asset key (B12 omitted: no feature uses it, saves ~10 % download)
BANDS = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B05": "rededge1",
    "B06": "rededge2",
    "B07": "rededge3",
    "B08": "nir",
    "B8A": "nir08",
    "B11": "swir16",
}
BAND_ORDER = list(BANDS)
# SCL classes treated as clear: 4 vegetation, 5 not-vegetated, 6 water, 7 unclassified
SCL_CLEAR = (4, 5, 6, 7)

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.TIF",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="1",
    GDAL_HTTP_USERAGENT="cropacre-fyp-prototype/0.1",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MULTIPLEX="YES",
    GDAL_HTTP_VERSION="2",
    GDAL_HTTP_TIMEOUT="25",         # a connection that dies (e.g. the PC sleeps) fails and is retried
    GDAL_HTTP_CONNECTTIMEOUT="30",
)


class keep_awake:
    """Ask Windows not to sleep while a long download/training runs (per-process request via
    SetThreadExecutionState; no power settings are changed). No-op on other systems."""

    def __enter__(self):
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass
        return False


@dataclass
class Grid:
    crs: str
    transform: rasterio.Affine
    width: int
    height: int

    @property
    def resolution(self) -> float:
        return self.transform.a

    @property
    def bounds(self):
        x0, y1 = self.transform.c, self.transform.f
        return (x0, y1 - self.height * self.resolution, x0 + self.width * self.resolution, y1)

    def to_json(self) -> dict:
        return dict(crs=self.crs, transform=list(self.transform)[:6], width=self.width, height=self.height)

    @staticmethod
    def from_json(d: dict) -> "Grid":
        return Grid(d["crs"], rasterio.Affine(*d["transform"]), d["width"], d["height"])


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


def make_grid(bbox_lonlat, resolution: float = 10.0) -> Grid:
    """Common UTM grid snapped to multiples of `resolution` covering the AOI."""
    lon_c = (bbox_lonlat[0] + bbox_lonlat[2]) / 2
    lat_c = (bbox_lonlat[1] + bbox_lonlat[3]) / 2
    epsg = utm_epsg_for(lon_c, lat_c)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform(
        [bbox_lonlat[0], bbox_lonlat[2], bbox_lonlat[0], bbox_lonlat[2]],
        [bbox_lonlat[1], bbox_lonlat[1], bbox_lonlat[3], bbox_lonlat[3]],
    )
    x0 = math.floor(min(xs) / resolution) * resolution
    x1 = math.ceil(max(xs) / resolution) * resolution
    y0 = math.floor(min(ys) / resolution) * resolution
    y1 = math.ceil(max(ys) / resolution) * resolution
    return Grid(
        crs=f"EPSG:{epsg}",
        transform=from_origin(x0, y1, resolution, resolution),
        width=int(round((x1 - x0) / resolution)),
        height=int(round((y1 - y0) / resolution)),
    )


def with_retries(fn, *args, attempts: int = 4, **kw):
    """Retry a remote read: GDAL does not retry truncated HTTP range responses by itself."""
    for k in range(attempts):
        try:
            return fn(*args, **kw)
        except Exception:
            if k == attempts - 1:
                raise
            time.sleep(2 * (k + 1))


def read_to_grid(href: str, grid: Grid, resampling=Resampling.bilinear, nodata=0) -> np.ndarray:
    """Read one band into the grid. Same-CRS sources (the normal case: S2 tiles share the
    AOI's UTM zone and 10/20 m lattice) use a direct windowed read, which fetches far fewer
    bytes than the GDAL warper; anything else falls back to WarpedVRT."""
    try:
        return _read_band(href, grid, resampling, nodata)
    except rasterio.errors.RasterioIOError:
        if not isinstance(href, str) or not href.startswith("https://sentinel-cogs.s3.us-west-2.amazonaws.com/"):
            raise
        from .range_reader import RangeReader
        return _read_band("band.tif", grid, resampling, nodata,
                          opener=lambda path, mode="rb": RangeReader(href))


def _read_band(href, grid, resampling, nodata, **options):
    from rasterio.windows import from_bounds

    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href, **options) as src:
            if src.crs and src.crs.to_string() == grid.crs:
                w = from_bounds(*grid.bounds, src.transform)
                inside = (w.col_off >= 0 and w.row_off >= 0 and w.col_off + w.width <= src.width
                          and w.row_off + w.height <= src.height)
                if inside:
                    return src.read(1, window=w, out_shape=(grid.height, grid.width), resampling=resampling)
            with WarpedVRT(
                src,
                crs=grid.crs,
                transform=grid.transform,
                width=grid.width,
                height=grid.height,
                resampling=resampling,
                src_nodata=nodata,
                nodata=nodata,
            ) as vrt:
                return vrt.read(1)


def search_items(bbox, start: str, end: str, max_cloud: float):
    from pystac_client import Client

    client = Client.open(EARTH_SEARCH)
    search = client.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
        max_items=1000,
    )
    items = list(search.items())
    items.sort(key=lambda it: it.datetime)
    return items


def _aoi_inside_item(item, bbox) -> bool:
    b = item.bbox
    return b[0] <= bbox[0] and b[1] <= bbox[1] and b[2] >= bbox[2] and b[3] >= bbox[3]


def _band_scale(item, asset_key, offset_already_in_dn: bool | None = None):
    """Scale/offset to reflectance. `offset_already_in_dn` (decided from the pixels, see
    `_offset_applied_empirically`) overrides the item's `earthsearch:boa_offset_applied` flag,
    which is wrong for some scenes: four S2C scenes of Feb-Mar 2025 over the demo AOI say False
    although their DNs are already offset-corrected (red p0.5 = 170 DN)."""
    rb = (item.assets[asset_key].extra_fields.get("raster:bands") or [{}])[0]
    scale = rb.get("scale", 1e-4)
    offset = rb.get("offset", 0.0)
    applied = item.properties.get("earthsearch:boa_offset_applied", False)
    if offset_already_in_dn is not None:
        applied = offset_already_in_dn
    if applied:
        offset = 0.0
    return scale, offset


def _offset_applied_empirically(red_dn: np.ndarray, clear: np.ndarray, metadata_flag) -> bool:
    """Decide whether the +1000 DN BOA offset is still in the data.

    Asymmetric, physics-based rule: surface reflectance cannot be negative, so if subtracting
    the offset would push more than 1 % of clear red pixels below zero (DN < 1000), the offset
    must already have been removed -> True, whatever the metadata says. Otherwise the metadata
    flag is trusted (a scene can legitimately have no dark pixels, e.g. bare soil after harvest,
    so a *high* minimum DN is not evidence that the offset is still present)."""
    v = red_dn[clear & (red_dn > 0)]
    if v.size >= 100 and np.mean(v < 1000) > 0.01:
        return True
    return bool(metadata_flag) if metadata_flag is not None else True


def _screen(item, grid):
    """AOI cloud screening from the (small, 20 m) SCL band. Returns (clear_fraction, scl) or None."""
    try:
        scl = with_retries(read_to_grid, item.assets["scl"].href, grid, Resampling.nearest)
    except Exception:
        return None
    if (scl > 0).mean() < 0.99:
        return None  # AOI not fully covered by this tile
    return float(np.isin(scl, SCL_CLEAR).mean()), scl


def thin_dates(candidates: list[tuple[str, float]], min_days_between: int) -> list[str]:
    """Keep the clearest acquisition in each consecutive window of `min_days_between` days."""
    from datetime import date as _d

    if min_days_between <= 1:
        return [d for d, _ in candidates]
    chosen: dict[int, tuple[str, float]] = {}
    t0 = _d.fromisoformat(candidates[0][0]) if candidates else None
    for d, frac in candidates:
        k = (_d.fromisoformat(d) - t0).days // min_days_between
        if k not in chosen or frac > chosen[k][1]:
            chosen[k] = (d, frac)
    return sorted(v[0] for v in chosen.values())


def fetch_cube(bbox, start, end, resolution=10.0, max_scene_cloud=60.0, min_clear_fraction=0.85,
               out_dir: str | Path | None = None, log=print, min_days_between: int = 8, workers: int = 12):
    """Download a co-registered, cloud-screened Sentinel-2 time series for the AOI.

    1. STAC search, one candidate item per acquisition day (prefer tiles containing the AOI).
    2. Parallel SCL screening of every day -> AOI clear fraction.
    3. Keep clear days, thinned to the clearest per `min_days_between`-day window
       (8 days still resolves crop phenology; S2A/B/C together revisit every ~2-3 days).
    4. Parallel download of all bands of the kept days.

    Returns dict(cube=uint16[T,B,H,W] reflectance*1e4 (0 = missing), dates, grid, meta).
    """
    grid = make_grid(bbox, resolution)
    items = search_items(bbox, start, end, max_scene_cloud)
    log(f"STAC: {len(items)} scenes with scene cloud < {max_scene_cloud}% in {start}..{end}")

    by_date: dict[str, object] = {}
    for it in sorted(items, key=lambda it: (not _aoi_inside_item(it, bbox), it.properties.get("eo:cloud_cover", 100))):
        by_date.setdefault(it.datetime.strftime("%Y-%m-%d"), it)
    dates_all = sorted(by_date)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        screened = dict(zip(dates_all, pool.map(lambda d: _screen(by_date[d], grid), dates_all)))
    clear = [(d, s[0]) for d, s in screened.items() if s is not None and s[0] >= min_clear_fraction]
    log(f"screening: {len(dates_all)} acquisition days, {len(clear)} with AOI clear >= {min_clear_fraction}")
    keep = thin_dates(clear, min_days_between)
    log(f"thinning to <= 1 per {min_days_between} days: {len(keep)} dates to download")

    tasks = [(d, b) for d in keep for b in BAND_ORDER]
    t_start = time.time()

    def _get(task):
        d, b = task
        return task, with_retries(read_to_grid, by_date[d].assets[BANDS[b]].href, grid)

    raw: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (task, arr) in enumerate(pool.map(_get, tasks), 1):
            raw[task] = arr
            if i % len(BAND_ORDER) == 0:
                log(f"  downloaded {i // len(BAND_ORDER)}/{len(keep)} dates "
                    f"({time.time() - t_start:.0f} s)")

    layers, scene_meta = [], []
    for d in keep:
        it = by_date[d]
        frac, scl = screened[d]
        # buffer clouds/shadows by 20 m to remove haze at cloud edges
        bad = ndimage.binary_dilation(~np.isin(scl, SCL_CLEAR), iterations=max(1, int(round(20 / resolution))))
        flag = it.properties.get("earthsearch:boa_offset_applied")
        emp = _offset_applied_empirically(raw[(d, "B04")], ~bad, flag)
        if flag is not None and bool(flag) != emp:
            log(f"  {d}: metadata boa_offset_applied={flag} contradicts pixel values -> using {emp}")
        stack = np.zeros((len(BAND_ORDER), grid.height, grid.width), dtype=np.uint16)
        for i, b in enumerate(BAND_ORDER):
            a = raw[(d, b)]
            scale, offset = _band_scale(it, BANDS[b], offset_already_in_dn=emp)
            v = np.clip(np.round((a.astype(np.float32) * scale + offset) * 10000), 1, 65535).astype(np.uint16)
            v[(a == 0) | bad] = 0
            stack[i] = v
        layers.append(stack)
        scene_meta.append(dict(date=d, id=it.id, clear_fraction=round(frac, 4),
                               scene_cloud=it.properties.get("eo:cloud_cover"),
                               offset_applied_metadata=flag, offset_applied_used=emp))

    if not layers:
        raise RuntimeError("No usable Sentinel-2 acquisitions; relax cloud thresholds or widen the season.")
    kept_dates = keep
    cube = np.stack(layers)
    meta = dict(bbox=list(bbox), start=start, end=end, bands=BAND_ORDER, dates=kept_dates,
                grid=grid.to_json(), scenes=scene_meta, source=f"{EARTH_SEARCH} / {COLLECTION}")
    if out_dir:
        save_cube(out_dir, cube, meta)
    return dict(cube=cube, dates=kept_dates, grid=grid, meta=meta)


def save_cube(out_dir, cube, meta):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "s2_cube.npz", cube=cube)
    (out / "s2_meta.json").write_text(json.dumps(meta, indent=2))


def load_cube(out_dir):
    out = Path(out_dir)
    meta = json.loads((out / "s2_meta.json").read_text())
    cube = np.load(out / "s2_cube.npz")["cube"]
    return dict(cube=cube, dates=meta["dates"], grid=Grid.from_json(meta["grid"]), meta=meta)


def reflectance(cube: np.ndarray) -> dict[str, np.ndarray]:
    """uint16 cube [T,B,H,W] -> dict band -> float32 [T,H,W] reflectance with NaN for missing."""
    out = {}
    for i, b in enumerate(BAND_ORDER):
        a = cube[:, i].astype(np.float32) / 10000.0
        a[cube[:, i] == 0] = np.nan
        out[b] = a
    return out


def rgb_composite(cube: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Cloud-free median true-colour composite as uint8 [H,W,3] for display."""
    r = reflectance(cube)
    rgb = np.stack([np.nanmedian(r[b], axis=0) for b in ("B04", "B03", "B02")], axis=-1)
    lo, hi = np.nanpercentile(rgb, 1), np.nanpercentile(rgb, 99)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1) ** gamma
    return (np.nan_to_num(rgb) * 255).astype(np.uint8)
