"""Module 1 - Field boundary delineation from a Sentinel-2 time series.

Design (evidence in docs/research/RESEARCH_ANALYSIS.md, section 3):

* Pretrained global models are not reliable here out of the box: FTW/PRUE field
  probability over the Mianwali AOI never reaches 0.5 (Pakistan absent from its
  training set), and FTW in Indian Punjab detected only 57 % of sub-1 ha plots
  (mIoU 0.41). So the core method is local and training-free, and FTW's boundary
  channel is fused in only as an additional edge cue.
* Multi-temporal edges: two neighbouring fields are often indistinguishable on
  one date but differ on another (different sowing dates / crops). Averaging
  gradient magnitude over all clear dates (Watkins & van Niekerk 2019; Planet /
  Sentinel Hub field-delineation marker) makes boundaries much more complete.
* Watershed segmentation on the edge map performed best among classical
  methods in Watkins & van Niekerk's multi-temporal Sentinel-2 comparison.
  SLIC and Felzenszwalb superpixels (the "clustering" idea raised in supervisor
  meeting 04) are implemented as alternatives so they can be compared.
* Region merging ("clustering" of segments): adjacent segments are merged when
  their mean NDVI time-profiles are similar AND the edge between them is weak,
  which removes over-segmentation inside one field.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features as rfeatures
from scipy import ndimage
from shapely.geometry import shape
from skimage import filters, segmentation
from skimage.feature import peak_local_max

from ..config import BoundaryConfig
from ..data.sentinel2 import Grid


@dataclass
class SegmentationResult:
    labels: np.ndarray  # int32 [h,w] at work resolution, 0 = not a field
    edge: np.ndarray  # float32 edge strength in [0,1]
    cropland: np.ndarray  # bool cropland mask
    work_transform: rasterio.Affine
    work_res: float
    fields: gpd.GeoDataFrame


# ----------------------------------------------------------------------------- helpers
def _zoom(a: np.ndarray, f: int, order: int = 1) -> np.ndarray:
    if f == 1:
        return a
    return ndimage.zoom(a, f, order=order, mode="nearest", grid_mode=True)


def _robust01(a: np.ndarray) -> np.ndarray:
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(v, [2, 98])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def _fill_nan(a: np.ndarray) -> np.ndarray:
    if not np.isnan(a).any():
        return a
    idx = ndimage.distance_transform_edt(np.isnan(a), return_distances=False, return_indices=True)
    return a[tuple(idx)]


def monthly_composites(stack: np.ndarray, dates: list[str]) -> np.ndarray:
    """[T,H,W] -> [M,H,W] monthly nan-median composites, gaps filled from the pixel's mean."""
    months = np.array([d[:7] for d in dates])
    with warnings.catch_warnings():  # all-NaN slices are expected (cloudy months)
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.stack([np.nanmedian(stack[months == m], axis=0) for m in sorted(set(months))])
        pix_mean = np.nan_to_num(np.nanmean(out, axis=0), nan=0.0)
    return np.where(np.isnan(out), pix_mean[None], out).astype(np.float32)


# ----------------------------------------------------------------------------- edges
def multitemporal_edges(refl: dict[str, np.ndarray], ndvi: np.ndarray, upsample: int) -> np.ndarray:
    """Mean (over clear dates) of Sobel gradient magnitude of normalised bands + NDVI."""
    T = ndvi.shape[0]
    acc = None
    cnt = None
    layers = ("B02", "B03", "B04", "B08", "B11")
    for t in range(T):
        feats = [refl[b][t] for b in layers] + [ndvi[t]]
        valid = np.isfinite(feats[-1])
        if valid.mean() < 0.5:
            continue
        g = np.zeros(_zoom(valid.astype(np.float32), upsample).shape, np.float32)
        for f in feats:
            fz = _zoom(_fill_nan(_robust01(f)).astype(np.float32), upsample)
            g += filters.sobel(fz)
        g /= len(feats)
        vz = _zoom(ndimage.binary_erosion(valid, iterations=1).astype(np.float32), upsample, order=0) > 0.5
        if acc is None:
            acc = np.zeros_like(g)
            cnt = np.zeros_like(g)
        acc[vz] += g[vz]
        cnt[vz] += 1
    edge = acc / np.maximum(cnt, 1)
    return _robust01(edge).astype(np.float32)


def cropland_mask(ndvi: np.ndarray, cfg: BoundaryConfig, upsample: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hi = np.nanpercentile(ndvi, 95, axis=0)
        lo = np.nanpercentile(ndvi, 5, axis=0)
    crop = (hi > cfg.crop_ndvi_max) & ((hi - lo) > cfg.crop_ndvi_amplitude)
    crop = ndimage.binary_opening(crop, iterations=1)
    crop = ndimage.binary_closing(crop, iterations=1)
    return _zoom(crop.astype(np.float32), upsample, order=0) > 0.5


# ----------------------------------------------------------------------------- segmentation
def _watershed(edge, crop, min_dist_px):
    e = filters.gaussian(edge, sigma=1.0)
    thr = np.percentile(e[crop], 45) if crop.any() else 0.5
    interior = (e < thr) & crop
    interior = ndimage.binary_opening(interior, iterations=1)
    dist = ndimage.distance_transform_edt(interior)
    comp, _ = ndimage.label(interior)
    peaks = peak_local_max(dist, min_distance=max(1, min_dist_px), labels=comp, exclude_border=False)
    markers = np.zeros(edge.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # components that got no peak still deserve a marker
    has = np.zeros(comp.max() + 1, bool)
    has[comp[markers > 0]] = True
    for c in np.nonzero(~has[1:])[0] + 1:
        ys, xs = np.nonzero(comp == c)
        k = len(ys) // 2
        markers[ys[k], xs[k]] = markers.max() + 1
    return segmentation.watershed(e, markers, mask=crop).astype(np.int32)


def _slic(profile_img, crop, target_px):
    n_seg = max(10, int(crop.sum() / max(target_px, 1)))
    lab = segmentation.slic(profile_img, n_segments=n_seg, compactness=0.1, mask=crop,
                            channel_axis=-1, start_label=1, enforce_connectivity=True)
    return lab.astype(np.int32)


def _felzenszwalb(profile_img, crop, min_px):
    lab = segmentation.felzenszwalb(profile_img, scale=50, sigma=0.5, min_size=max(4, min_px),
                                    channel_axis=-1) + 1
    lab[~crop] = 0
    # split label pieces that are disconnected after masking
    out = np.zeros_like(lab, dtype=np.int32)
    nxt = 1
    for l in np.unique(lab[lab > 0]):
        comp, n = ndimage.label(lab == l)
        out[comp > 0] = comp[comp > 0] + nxt - 1
        nxt += n
    return out


# ----------------------------------------------------------------------------- merging
def _relabel(lab):
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(lab.shape)
    if u[0] != 0:
        return (inv + 1).astype(np.int32)
    return inv.astype(np.int32)


def _segment_profiles(lab, profiles):
    """Mean of each channel per segment -> [n_labels+1, C]."""
    n = lab.max() + 1
    flat = lab.ravel()
    cnt = np.bincount(flat, minlength=n).astype(np.float64)
    out = np.zeros((n, profiles.shape[0]), np.float64)
    for c in range(profiles.shape[0]):
        out[:, c] = np.bincount(flat, weights=profiles[c].ravel(), minlength=n) / np.maximum(cnt, 1)
    return out, cnt


def _adjacency(lab, edge):
    """Pairs (a<b), mean edge along their shared border and border length (pixels)."""
    pairs = []
    vals = []
    for a, b, ea, eb in ((lab[:, :-1], lab[:, 1:], edge[:, :-1], edge[:, 1:]),
                         (lab[:-1, :], lab[1:, :], edge[:-1, :], edge[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        lo = np.minimum(a[m], b[m]).astype(np.int64)
        hi = np.maximum(a[m], b[m]).astype(np.int64)
        pairs.append(lo * (lab.max() + 1) + hi)
        vals.append(np.maximum(ea[m], eb[m]))
    keys = np.concatenate(pairs)
    v = np.concatenate(vals)
    uk, inv = np.unique(keys, return_inverse=True)
    s = np.bincount(inv, weights=v)
    c = np.bincount(inv)
    n = lab.max() + 1
    return uk // n, uk % n, s / c, c


def merge_similar(lab, profiles, edge, max_dist, max_edge, iters=15):
    """Greedy pairwise merging of adjacent segments with similar temporal profiles."""
    lab = _relabel(lab)
    for _ in range(iters):
        if lab.max() < 2:
            break
        prof, _ = _segment_profiles(lab, profiles)
        a, b, emean, _ = _adjacency(lab, edge)
        if a.size == 0:
            break
        d = np.sqrt(np.mean((prof[a] - prof[b]) ** 2, axis=1))
        ok = (d < max_dist) & (emean < max_edge)
        if not ok.any():
            break
        order = np.argsort(d[ok])
        a, b = a[ok][order], b[ok][order]
        mapping = np.arange(lab.max() + 1)
        used = np.zeros(lab.max() + 1, bool)
        for x, y in zip(a, b):
            if used[x] or used[y]:
                continue
            mapping[y] = x
            used[x] = used[y] = True
        lab = _relabel(mapping[lab])
    return lab


def absorb_small(lab, edge, min_px):
    """Merge segments smaller than min_px into the neighbour with the longest shared border."""
    lab = _relabel(lab)
    for _ in range(3):
        cnt = np.bincount(lab.ravel())
        small = np.nonzero(cnt < min_px)[0]
        small = small[small > 0]
        if small.size == 0:
            break
        a, b, _, length = _adjacency(lab, edge)
        mapping = np.arange(lab.max() + 1)
        best = {}
        for x, y, L in zip(a, b, length):
            for s, o in ((x, y), (y, x)):
                if cnt[s] < min_px and cnt[o] >= cnt[s]:
                    if L > best.get(s, (0, 0))[0]:
                        best[s] = (L, o)
        for s, (_, o) in best.items():
            mapping[s] = o
        lab = _relabel(mapping[lab])
    cnt = np.bincount(lab.ravel())
    lab[cnt[lab] < min_px] = 0
    return _relabel(lab)


# ----------------------------------------------------------------------------- vectorise
def polygonize(lab, transform, crs, simplify_m=0.0) -> gpd.GeoDataFrame:
    geoms, ids = [], []
    for geom, val in rfeatures.shapes(lab.astype(np.int32), mask=lab > 0, transform=transform, connectivity=4):
        geoms.append(shape(geom))
        ids.append(int(val))
    gdf = gpd.GeoDataFrame({"field_id": ids}, geometry=geoms, crs=crs)
    gdf = gdf.dissolve(by="field_id", as_index=False)
    if simplify_m > 0:
        gdf["geometry"] = gdf.geometry.simplify(simplify_m, preserve_topology=True)
    gdf["geometry"] = gdf.geometry.buffer(0)
    return gdf


# ----------------------------------------------------------------------------- main entry
def delineate(refl: dict[str, np.ndarray], ndvi: np.ndarray, dates: list[str], grid: Grid,
              cfg: BoundaryConfig, ftw_boundary: np.ndarray | None = None, log=print) -> SegmentationResult:
    u = max(1, int(cfg.upsample))
    work_res = grid.resolution / u
    work_tr = rasterio.Affine(work_res, 0, grid.transform.c, 0, -work_res, grid.transform.f)
    px_area = work_res ** 2

    log(f"[M1] multi-temporal edges over {ndvi.shape[0]} dates at {work_res:g} m")
    edge = multitemporal_edges(refl, ndvi, u)
    if cfg.use_ftw and ftw_boundary is not None and np.nanmax(ftw_boundary) > 0:
        fb = _zoom(ftw_boundary, u)
        fb = _robust01(fb)  # FTW is under-confident here -> use it as a *relative* cue
        edge = (1 - cfg.ftw_weight) * edge + cfg.ftw_weight * fb
        log(f"[M1] fused FTW boundary cue (weight {cfg.ftw_weight})")
    crop = cropland_mask(ndvi, cfg, u)
    log(f"[M1] cropland mask: {crop.mean() * 100:.1f}% of AOI")

    monthly = monthly_composites(ndvi, dates)  # [M,H,W]
    prof_img = np.stack([_zoom(m, u) for m in monthly])  # [M,h,w]
    min_px = int(np.ceil(cfg.min_field_m2 / px_area))

    if cfg.method == "watershed":
        lab = _watershed(edge, crop, int(round(cfg.marker_min_distance_m / work_res)))
    elif cfg.method == "slic":
        lab = _slic(np.moveaxis(prof_img, 0, -1), crop, target_px=int(5000 / px_area))
    elif cfg.method == "felzenszwalb":
        lab = _felzenszwalb(np.moveaxis(prof_img, 0, -1), crop, min_px)
    else:
        raise ValueError(f"unknown boundary method {cfg.method}")
    log(f"[M1] {cfg.method}: {lab.max()} initial segments")

    lab = merge_similar(lab, prof_img, edge, cfg.merge_profile_distance, cfg.merge_edge_max)
    log(f"[M1] after profile/edge merging: {lab.max()} segments")
    lab = absorb_small(lab, edge, min_px)
    log(f"[M1] after small-segment absorption (< {cfg.min_field_m2:g} m2): {lab.max()} fields")

    gdf = polygonize(lab, work_tr, grid.crs, cfg.simplify_m)
    cnt = np.bincount(lab.ravel())
    # Independent raster measurement at the SENSOR resolution (10 m): count native pixels whose
    # majority (centre-sampled) label is the field. The polygons themselves are exact 5 m pixel
    # outlines, so a 5 m count would just repeat the polygon area.
    native = lab[u // 2::u, u // 2::u]
    cnt_native = np.bincount(native.ravel(), minlength=lab.max() + 1)
    gdf["area_m2_raster"] = cnt_native[gdf.field_id.values] * grid.resolution ** 2
    gdf["large_segment"] = cnt[gdf.field_id.values] * px_area > cfg.max_field_m2
    # mean boundary strength around each field = a simple delineation-confidence proxy
    ring = (ndimage.grey_dilation(lab, size=3) != lab) & (lab > 0)
    s = np.bincount(lab[ring], weights=edge[ring], minlength=lab.max() + 1)
    c = np.bincount(lab[ring], minlength=lab.max() + 1)
    gdf["boundary_strength"] = (s / np.maximum(c, 1))[gdf.field_id.values].round(3)
    return SegmentationResult(lab, edge, crop, work_tr, work_res, gdf)
