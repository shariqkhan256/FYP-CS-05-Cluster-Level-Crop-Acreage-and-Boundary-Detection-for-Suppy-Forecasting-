"""Module 2a - Per-field temporal features for crop identification.

For every delineated field:
  1. Zonal mean of every spectral index (NDVI, EVI, red-edge chlorophyll
     indices, NDMI) on every clear date, using only *pure* 10 m pixels that
     lie completely inside the field. This mirrors the negative buffer used
     in the Indian-Punjab FTW study and removes mixed edge pixels, which matter
     for small Punjab fields (mean 0.5-0.6 ha).
  2. Cloud-residue spikes removed (sharp NDVI drop vs both neighbours).
  3. Interpolation to a regular time grid (default 10 days) and
     Savitzky-Golay smoothing, the standard approach for S2 crop time series.
  4. Phenology metrics from NDVI and CIre: peak value/time, start/end of
     season (50 % amplitude), season length, integral, green-up rate, number
     of growing seasons (Punjab fields are often double-cropped rabi + kharif).
  5. Optional AlphaEarth 64-d annual embedding (field mean).
"""

from __future__ import annotations

import warnings
from datetime import date as _date

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from ..indices import BROADBAND, CHLOROPHYLL, MOISTURE, VALID_RANGE, compute_indices


def native_label_map(work_labels: np.ndarray, upsample: int, pure: bool = True) -> np.ndarray:
    """Collapse work-resolution labels to the 10 m grid. pure=True keeps only pixels whose
    u x u sub-pixels all belong to the same field (else 0)."""
    u = upsample
    h, w = work_labels.shape[0] // u, work_labels.shape[1] // u
    blk = work_labels[: h * u, : w * u].reshape(h, u, w, u).transpose(0, 2, 1, 3).reshape(h, w, u * u)
    first = blk[..., 0]
    if pure:
        same = (blk == first[..., None]).all(-1)
        return np.where(same, first, 0).astype(np.int32)
    # majority
    out = np.zeros((h, w), np.int32)
    for k in range(u * u):
        cand = blk[..., k]
        cnt = (blk == cand[..., None]).sum(-1)
        better = cnt * 2 > u * u
        out[better] = cand[better]
    return out


def zonal_means(labels: np.ndarray, stack: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """stack [T,H,W] (NaN missing) -> means [n+1, T] and valid pixel counts [n+1, T]."""
    flat = labels.ravel()
    T = stack.shape[0]
    means = np.full((n + 1, T), np.nan)
    counts = np.zeros((n + 1, T))
    for t in range(T):
        v = stack[t].ravel()
        ok = np.isfinite(v) & (flat > 0)
        c = np.bincount(flat[ok], minlength=n + 1)
        s = np.bincount(flat[ok], weights=v[ok], minlength=n + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            means[:, t] = np.where(c > 0, s / c, np.nan)
        counts[:, t] = c
    return means, counts


def _doy(dates, start):
    s = _date.fromisoformat(start)
    return np.array([(_date.fromisoformat(d) - s).days for d in dates], float)


def despike(series: np.ndarray, thr: float = 0.10) -> np.ndarray:
    """NaN-out observations that drop > thr below both valid neighbours (cloud residue)."""
    out = series.copy()
    for i in range(out.shape[0]):
        idx = np.nonzero(np.isfinite(out[i]))[0]
        if idx.size < 3:
            continue
        v = out[i, idx]
        bad = np.zeros(idx.size, bool)
        bad[1:-1] = (v[1:-1] < v[:-2] - thr) & (v[1:-1] < v[2:] - thr)
        out[i, idx[bad]] = np.nan
    return out


def regularize(series: np.ndarray, t_obs: np.ndarray, t_reg: np.ndarray, min_obs: int = 4,
               smooth_window: int = 5) -> np.ndarray:
    out = np.full((series.shape[0], t_reg.size), np.nan)
    for i in range(series.shape[0]):
        ok = np.isfinite(series[i])
        if ok.sum() < min_obs:
            continue
        y = np.interp(t_reg, t_obs[ok], series[i, ok])
        if t_reg.size >= smooth_window:
            y = savgol_filter(y, smooth_window, 2, mode="interp")
        out[i] = y
    return out


def phenology(reg: np.ndarray, t_reg: np.ndarray, prefix: str) -> pd.DataFrame:
    rows = []
    for y in reg:
        if not np.isfinite(y).all():
            rows.append({})
            continue
        ip = int(np.argmax(y))
        vmax, vmin = y[ip], np.min(y)
        amp = vmax - vmin
        base_l = np.min(y[: ip + 1])
        base_r = np.min(y[ip:])
        sos_thr = base_l + 0.5 * (vmax - base_l)
        eos_thr = base_r + 0.5 * (vmax - base_r)
        left = np.nonzero(y[: ip + 1] < sos_thr)[0]
        right = np.nonzero(y[ip:] < eos_thr)[0]
        sos = t_reg[left[-1]] if left.size else t_reg[0]
        eos = t_reg[ip + right[0]] if right.size else t_reg[-1]
        # NDVI: absolute 0.15 prominence; other indices have other scales -> 30 % of amplitude
        prom = 0.15 if prefix == "NDVI" else max(0.3 * amp, 1e-6)
        peaks, _ = find_peaks(y, prominence=prom)
        dt = t_reg[1] - t_reg[0] if t_reg.size > 1 else 1
        rows.append({
            f"{prefix}_max": vmax, f"{prefix}_min": vmin, f"{prefix}_amp": amp,
            f"{prefix}_peak_day": t_reg[ip], f"{prefix}_sos_day": sos, f"{prefix}_eos_day": eos,
            f"{prefix}_los_days": eos - sos,
            f"{prefix}_integral": float(np.sum(y - vmin) * dt),
            f"{prefix}_greenup_rate": float(np.max(np.diff(y)) / dt) if y.size > 1 else 0.0,
            f"{prefix}_n_seasons": int(len(peaks)),
        })
    return pd.DataFrame(rows)


def build_field_features(refl: dict, dates: list[str], season_start: str, season_end: str,
                         work_labels: np.ndarray, upsample: int, field_ids: np.ndarray,
                         step_days: int = 10, aef: np.ndarray | None = None, log=print):
    """Returns (features DataFrame indexed by field_id, long-form smoothed series DataFrame,
    feature-group dict)."""
    idx = compute_indices(refl)
    lab = native_label_map(work_labels, upsample, pure=True)
    lab_major = native_label_map(work_labels, upsample, pure=False)
    n = int(work_labels.max())
    # fields with too few pure pixels fall back to majority pixels
    pure_cnt = np.bincount(lab.ravel(), minlength=n + 1)
    weak = np.nonzero(pure_cnt < 3)[0]
    weak = weak[weak > 0]
    if weak.size:
        m = np.isin(lab_major, weak) & (lab == 0)
        lab = lab.copy()
        lab[m] = lab_major[m]
    log(f"[M2] zonal statistics on pure pixels for {n} fields ({weak.size} small fields use majority pixels)")

    t_obs = _doy(dates, season_start)
    t_end = (_date.fromisoformat(season_end) - _date.fromisoformat(season_start)).days
    t_reg = np.arange(0, t_end + 1, step_days, dtype=float)

    raw = {k: zonal_means(lab, v, n)[0] for k, v in idx.items()}
    spike = np.isnan(despike(raw["NDVI"])) & np.isfinite(raw["NDVI"])
    for k in raw:
        raw[k][spike] = np.nan

    feats = {}
    groups = {"broadband": [], "chlorophyll": [], "moisture": [], "phenology": [], "aef": []}
    series_long = []
    for k, ser in raw.items():
        reg = np.clip(regularize(ser, t_obs, t_reg), *VALID_RANGE[k])  # SG smoothing can overshoot
        grp = "broadband" if k in BROADBAND else "chlorophyll" if k in CHLOROPHYLL else "moisture"
        for j, t in enumerate(t_reg):
            col = f"{k}_d{int(t):03d}"
            feats[col] = reg[:, j]
            groups[grp].append(col)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for stat, fn in (("mean", np.nanmean), ("std", np.nanstd), ("p10", lambda a, axis: np.nanpercentile(a, 10, axis=axis)),
                             ("p90", lambda a, axis: np.nanpercentile(a, 90, axis=axis))):
                col = f"{k}_{stat}"
                feats[col] = fn(ser, axis=1)
                groups[grp].append(col)
        if k in ("NDVI", "CIre", "NDRE", "MTCI", "EVI"):
            df = pd.DataFrame(reg[field_ids], columns=t_reg.astype(int))
            df["field_id"] = field_ids
            series_long.append(df.melt(id_vars="field_id", var_name="day", value_name="value").assign(index=k))
        if k in ("NDVI", "CIre"):
            ph = phenology(reg, t_reg, k)
            for c in ph.columns:  # one row per label 0..n
                feats[c] = ph[c].to_numpy()
                groups["phenology"].append(c)

    if aef is not None:
        log("[M2] adding AlphaEarth embedding means")
        for d in range(aef.shape[0]):
            col = f"AEF_{d:02d}"
            feats[col] = zonal_means(lab, aef[d][None], n)[0][:, 0]
            groups["aef"].append(col)

    F = pd.DataFrame(feats).iloc[field_ids].copy()
    F.index = pd.Index(field_ids, name="field_id")
    F["n_clear_obs"] = np.isfinite(raw["NDVI"][field_ids]).sum(1)
    F["n_pure_pixels"] = pure_cnt[field_ids]
    series = pd.concat(series_long, ignore_index=True) if series_long else pd.DataFrame()
    series["date"] = pd.to_datetime(season_start) + pd.to_timedelta(series["day"].astype(int), unit="D")
    groups = {g: [c for c in cols if c in F] for g, cols in groups.items()}
    groups["ndvi_only"] = [c for c in F if c.startswith("NDVI_")]
    return F, series, groups, t_reg
