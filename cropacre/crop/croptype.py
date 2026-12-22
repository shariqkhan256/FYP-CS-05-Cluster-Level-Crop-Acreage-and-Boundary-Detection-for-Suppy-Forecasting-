"""Module 2b - Crop-type identification trained on a real Pakistan field survey.

Ground truth
------------
Ali, Fraz, Ullah & Zafar (2026), "Conformal Crop Classification Across Regions with
Sentinel-2 Time Series" - dataset Zenodo 10.5281/zenodo.22806699 (CC-BY-4.0): 85,618
fields surveyed by the Asian Development Bank crop-type survey in 79 districts of
Pakistan, Rabi 2022-23 (Oct-Apr, 26,428 fields) and Kharif 2023 (May-Nov, 59,190
fields), each a 7-month x 28-channel Sentinel-2 tensor. Mianwali itself is in it
(908 Rabi, 968 Kharif fields), as are its Thal neighbours Bhakkar, Khushab, Layyah.

Method (choices and evidence: docs/research/CROP_IDENTIFICATION.md)
------
1. Features: the 28 survey channels per month, plus chlorophyll / red-edge indices
   computed from the band means (CIre, NDRE, MTCI, GCVI) and NDVI/CIre seasonal
   summaries.
2. Classifier: LightGBM on the engineered features, averaged 50/50 with a small temporal
   CNN (TempCNN, Pelletier et al. 2019) on the raw monthly tensor - two different kinds of
   model whose errors differ. One model per season; classes under 1 % of a season are
   dropped as off-season rarities (as in the paper). The ensemble raised macro-F1 in all
   four held-out tests (docs/research/LITERATURE_REVIEW_2026.md section 8.3). Without
   PyTorch installed the model falls back to LightGBM alone. The TempCNN trains on an NVIDIA
   GPU when PyTorch has CUDA support for it (e.g. RTX 5070 with a CUDA 12.8+ build), else on
   the CPU; set CROPACRE_DEVICE=cpu or =cuda to force one (docs/WORKSTATION_SETUP.md).
3. Evaluation the honest way: folds grouped by district (no district on both sides),
   plus "leave-Mianwali-out" - trained without Mianwali, tested on Mianwali's own
   surveyed fields - which is the accuracy to expect in our AOI.
4. Prediction sets with region-robust split conformal calibration (the paper's fix for
   the "geographic coverage gap"): one threshold per district, then a conservative
   quantile across districts.
5. Open-set flags, because the survey has no gram, fodder, vegetables or orchards:
   "not cropped" when the season's peak NDVI is below the 1st percentile of surveyed
   crop fields, and "unfamiliar" when a field is further (in feature space) from the
   training fields of its predicted crop than 99 % of held-out survey fields are.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.composites import SPECTRAL, VARIABLES

ZENODO_RECORD = "22806700"
ZENODO_DOI = "10.5281/zenodo.22806699"
DATA_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/crop-sits.rar/content"
CITATION = ("Ali, R.M.S., Fraz, M.M., Ullah, S., Zafar, Z. (2026). Conformal Crop Classification Across "
            "Regions with Sentinel-2 Time Series. Dataset: Zenodo " + ZENODO_DOI +
            " (ground truth: Asian Development Bank crop-type survey of Pakistan). CC-BY-4.0.")

# Season windows of the training survey. A model trained on one window must be applied to
# the same calendar months of another year.
SEASONS = {
    "rabi": dict(first_month=10, n_months=7, label="Rabi", months="Oct-Apr"),
    "kharif": dict(first_month=5, n_months=7, label="Kharif", months="May-Nov"),
}
MIN_CLASS_SHARE = 0.01
ALPHA = 0.10        # prediction sets target 90 % coverage
TAU = 0.90          # region-robust: 90th percentile of per-district thresholds
NOVELTY_Q = 0.99
FALLOW_Q = 0.01
TEMPCNN_WEIGHT = 0.5      # plain average of the two models' probabilities
TEMPCNN_SEEDS = (0, 1)    # two networks, averaged
TEMPCNN_EPOCHS = 15
TEMPCNN_BATCH = 1024

V = len(VARIABLES)
IDX = {k: i for i, k in enumerate(VARIABLES)}
BROADBAND_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
REDEDGE_BANDS = ["B5", "B6", "B7", "B8A"]
FEATURE_SETS = ("broadband", "rededge", "chlorophyll")


def season_window(season: str, harvest_year: int) -> tuple[str, str]:
    """Rabi 2026 = Oct 2025 .. Apr 2026; Kharif 2026 = May .. Nov 2026."""
    s = SEASONS[season]
    y0 = harvest_year - 1 if season == "rabi" else harvest_year
    start = pd.Timestamp(year=y0, month=s["first_month"], day=1)
    end = start + pd.DateOffset(months=s["n_months"]) - pd.DateOffset(days=1)
    return start.date().isoformat(), end.date().isoformat()


def season_name(season: str, harvest_year: int) -> str:
    return f"Rabi {harvest_year - 1}-{str(harvest_year)[2:]}" if season == "rabi" else f"Kharif {harvest_year}"


# ----------------------------------------------------------------------------- reference data
def reference_dir(cache: Path) -> Path:
    return Path(cache) / "pk_crop_sits"


def ensure_reference(cache: Path, log=print) -> Path:
    """Download + unpack the survey tensors once (51 MB RAR, CC-BY-4.0)."""
    d = reference_dir(cache)
    if (d / "X_rabi.npy").exists() and (d / "X_kharif.npy").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    rar = d / "crop-sits.rar"
    if not rar.exists():
        log(f"croptype: downloading survey dataset ({ZENODO_DOI}, ~51 MB)")
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "cropacre-fyp-prototype/0.1"})
        with urllib.request.urlopen(req, timeout=600) as r, open(rar, "wb") as f:
            shutil.copyfileobj(r, f)
    # RAR5: bsdtar (Windows 10+ ships it as System32\tar.exe; `bsdtar` on Linux/macOS) or unrar/7z
    for cmd in (["C:/Windows/System32/tar.exe", "-xf", str(rar), "-C", str(d)], ["bsdtar", "-xf", str(rar), "-C", str(d)],
                ["unrar", "x", "-o+", str(rar), str(d)], ["7z", "x", "-y", f"-o{d}", str(rar)]):
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            if (d / "X_rabi.npy").exists():
                return d
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    raise RuntimeError(f"Could not unpack {rar}: install bsdtar, unrar or 7-Zip, or extract it into {d} by hand.")


def load_reference(cache: Path, season: str, log=print):
    d = ensure_reference(cache, log)
    X = np.load(d / f"X_{season}.npy").astype(np.float32)
    meta = pd.read_csv(d / f"meta_{season}.csv")
    y = meta["crop_type"].astype(str).values
    share = pd.Series(y).value_counts(normalize=True)
    keep_cls = share[share >= MIN_CLASS_SHARE].index
    keep = np.isin(y, keep_cls)
    return X[keep], y[keep], meta[keep].reset_index(drop=True)


# ----------------------------------------------------------------------------- features
def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return np.where(np.isfinite(r), r, np.nan)


def engineer(X: np.ndarray, feature_set: str = "chlorophyll") -> pd.DataFrame:
    """X [N, 7, 28] (survey layout) -> feature table.

    broadband   : B2 B3 B4 B8 B11 B12 + NDVI EVI NDWI SAVI (mean & sd), NDVI seasonal summary
    rededge     : + B5 B6 B7 B8A (mean & sd)
    chlorophyll : + CIre, NDRE, MTCI, GCVI per month (from band means), CIre seasonal summary
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(feature_set)
    N, T, _ = X.shape
    mean = {k: X[:, :, IDX[k]] for k in VARIABLES}
    sd = {k: X[:, :, V + IDX[k]] for k in VARIABLES}
    cols: dict[str, np.ndarray] = {}
    keys = BROADBAND_BANDS + ["NDVI", "EVI", "NDWI", "SAVI"]
    if feature_set in ("rededge", "chlorophyll"):
        keys = keys + REDEDGE_BANDS
    for k in keys:
        for t in range(T):
            cols[f"{k}_m{t}"] = mean[k][:, t]
            cols[f"{k}_sd{t}"] = sd[k][:, t]

    def summary(name, s):
        cols[f"{name}_max"] = np.nanmax(s, 1)
        cols[f"{name}_argmax"] = np.nanargmax(np.nan_to_num(s, nan=-9), 1).astype(float)
        cols[f"{name}_min"] = np.nanmin(s, 1)
        cols[f"{name}_range"] = cols[f"{name}_max"] - cols[f"{name}_min"]
        cols[f"{name}_sum"] = np.nansum(s, 1)
        for t in range(T - 1):
            cols[f"{name}_diff{t}"] = s[:, t + 1] - s[:, t]

    summary("NDVI", mean["NDVI"])
    if feature_set == "chlorophyll":
        chl = chlorophyll_indices(mean)
        for k, s in chl.items():
            for t in range(T):
                cols[f"{k}_m{t}"] = s[:, t]
        summary("CIre", chl["CIre"])
    return pd.DataFrame(cols).astype(np.float32)


def chlorophyll_indices(mean: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Red-edge / chlorophyll indices from field-mean bands (scale-free ratios).

    CIre = B7/B5 - 1 and GCVI = B8/B3 - 1 (Gitelson et al. 2003, 2005), NDRE =
    (B8A-B5)/(B8A+B5), MTCI = (B6-B5)/(B5-B4) (Dash & Curran 2004)."""
    b = mean
    return {
        "CIre": np.clip(_ratio(b["B7"], b["B5"]) - 1, -1, 15),
        "NDRE": np.clip(_ratio(b["B8A"] - b["B5"], b["B8A"] + b["B5"]), -1, 1),
        "MTCI": np.clip(_ratio(b["B6"] - b["B5"], b["B5"] - b["B4"]), -10, 15),
        "GCVI": np.clip(_ratio(b["B8"], b["B3"]) - 1, -1, 20),
    }


def peak_ndvi(X: np.ndarray) -> np.ndarray:
    return np.nanmax(X[:, :, IDX["NDVI"]], 1)


# ----------------------------------------------------------------------------- model
def _class_weights(y: np.ndarray) -> np.ndarray:
    """Square-root inverse frequency: lifts minority crops without discarding the area
    prior of dominant ones (full balancing inflates small-class false positives, which
    biases mapped acreage)."""
    vc = pd.Series(y).value_counts()
    w = (vc.max() / vc) ** 0.5
    return pd.Series(y).map(w).values


def make_lgbm(seed: int = 0, n_estimators: int = 250):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=n_estimators, learning_rate=0.08, num_leaves=31, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=1.0, max_bin=127,
                          random_state=seed, n_jobs=-1, verbose=-1)


# ----------------------------------------------------------------------------- TempCNN
def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


_DEVICE = None


def tempcnn_device(torch=None):
    """Where the TempCNN runs: "cuda" when a usable NVIDIA GPU is present, else "cpu".

    CROPACRE_DEVICE=cpu|cuda|auto overrides the choice. "auto" (the default) also runs one tiny
    kernel on the GPU first, so a PyTorch build without kernels for the card (for example a
    CUDA 12.6 build on an RTX 50-series GPU) falls back to the CPU instead of crashing."""
    global _DEVICE
    torch = torch or _torch()
    if torch is None:
        return "cpu"
    want = os.environ.get("CROPACRE_DEVICE", "auto").strip().lower()
    if want == "cpu":
        return "cpu"
    if want == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CROPACRE_DEVICE=cuda but PyTorch sees no CUDA GPU "
                               "(CPU-only PyTorch build, or no NVIDIA driver)")
        return "cuda"
    if _DEVICE is None:
        _DEVICE = "cpu"
        if torch.cuda.is_available():
            try:
                (torch.ones(8, device="cuda") * 2).sum().item()
                _DEVICE = "cuda"
            except Exception as e:  # noqa: BLE001 - any CUDA failure means "use the CPU"
                print(f"    TempCNN: CUDA GPU found but not usable ({str(e).splitlines()[0]}); using the CPU")
    return _DEVICE


def _device_name(torch, dev: str) -> str:
    return f"GPU {torch.cuda.get_device_name(0)}" if dev == "cuda" else "CPU"


def _tempcnn_net(torch, c_in: int, n_cls: int, T: int, h: int = 64, drop: float = 0.3):
    """Pelletier et al. (2019): three 1-D convolutions over the months, then a dense layer."""
    nn = torch.nn

    def blk(i, o):
        return [nn.Conv1d(i, o, 3, padding=1), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(drop)]

    return nn.Sequential(*blk(c_in, h), *blk(h, h), *blk(h, h), nn.Flatten(), nn.Linear(h * T, 128),
                         nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, n_cls))


class TempCNNEnsemble:
    """Small temporal CNNs on the survey-layout tensor [N, months, 28]; picklable without PyTorch
    (weights are stored as numpy arrays)."""

    def __init__(self, classes: list[str], seeds=TEMPCNN_SEEDS, epochs=TEMPCNN_EPOCHS, batch=TEMPCNN_BATCH):
        self.classes, self.seeds, self.epochs, self.batch = list(classes), tuple(seeds), epochs, batch
        self.states: list[dict] = []

    def _prep(self, X: np.ndarray) -> np.ndarray:
        Z = np.log1p(np.clip(X, -0.99, None))           # tame heavy-tailed reflectances
        if not hasattr(self, "mu"):
            self.mu, self.sd = np.nanmean(Z, (0, 1)), np.nanstd(Z, (0, 1)) + 1e-6
        Z = (Z - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0).astype(np.float32).transpose(0, 2, 1)   # missing -> channel mean

    def fit(self, X: np.ndarray, y: np.ndarray, log=print):
        torch = _torch()
        torch.set_flush_denormal(True)
        dev = tempcnn_device(torch)
        if dev == "cuda":
            torch.backends.cudnn.benchmark = True
        # the whole training set fits on the GPU (85k fields x 7 months x 28 channels ~ 70 MB)
        Xt = torch.from_numpy(self._prep(X)).to(dev)
        yt = torch.from_numpy(np.array([self.classes.index(c) for c in y], dtype=np.int64)).to(dev)
        wt = torch.from_numpy(_class_weights(y).astype(np.float32)).to(dev)
        self.T = X.shape[1]
        steps = int(np.ceil(len(y) / self.batch))
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = _tempcnn_net(torch, X.shape[2], len(self.classes), self.T).to(dev)
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=self.epochs * steps)
            net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(len(yt), device=dev)
                for i in range(0, len(yt), self.batch):
                    b = perm[i:i + self.batch]
                    loss = torch.nn.functional.cross_entropy(net(Xt[b]), yt[b], reduction="none")
                    loss = (loss * wt[b]).sum() / wt[b].sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
            self.states.append({k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
            log(f"    TempCNN {len(self.states)}/{len(self.seeds)} trained on {len(y)} fields "
                f"({_device_name(torch, dev)})")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch = _torch()
        dev = tempcnn_device(torch)
        Z = self._prep(X)
        out = []
        for st in self.states:
            net = _tempcnn_net(torch, X.shape[2], len(self.classes), self.T)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in st.items()})
            net.to(dev).eval()
            parts = []
            with torch.no_grad():
                for i in range(0, len(Z), 16384):          # bounded memory on GPU and CPU
                    xb = torch.from_numpy(Z[i:i + 16384]).to(dev)
                    parts.append(torch.softmax(net(xb), 1).cpu().numpy())
            out.append(np.concatenate(parts) if parts else np.zeros((0, len(self.classes)), np.float32))
        return np.mean(out, 0)


def fit_season_models(F: pd.DataFrame, X: np.ndarray, y: np.ndarray, classes: list[str], seed: int = 0,
                      n_estimators: int = 250, ensemble: bool = True, log=print):
    """LightGBM on the features, plus (when PyTorch is available) the TempCNN ensemble on the tensor."""
    m = make_lgbm(seed, n_estimators).fit(F, y, sample_weight=_class_weights(y))
    cnn = TempCNNEnsemble(classes).fit(X, y, log) if ensemble and _torch() is not None else None
    return m, cnn


def combined_proba(lgbm, cnn, F: pd.DataFrame, X: np.ndarray, classes: list[str]) -> np.ndarray:
    P = np.zeros((len(F), len(classes)))
    P[:, [classes.index(c) for c in lgbm.classes_]] = lgbm.predict_proba(F)
    if cnn is not None:
        Pc = np.zeros_like(P)
        Pc[:, [classes.index(c) for c in cnn.classes]] = cnn.predict_proba(X)
        P = (1 - TEMPCNN_WEIGHT) * P + TEMPCNN_WEIGHT * Pc
    return P


def grouped_oof(F: pd.DataFrame, X: np.ndarray, y: np.ndarray, groups: np.ndarray, classes: list[str],
                folds: int = 5, seed: int = 0, n_estimators: int = 250, ensemble: bool = True,
                log=print) -> np.ndarray:
    """Out-of-fold class probabilities with folds grouped by district."""
    from sklearn.model_selection import StratifiedGroupKFold

    P = np.zeros((len(y), len(classes)))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(cv.split(F, y, groups)):
        m, cnn = fit_season_models(F.iloc[tr], X[tr], y[tr], classes, seed, n_estimators, ensemble, log)
        P[te] = combined_proba(m, cnn, F.iloc[te], X[te], classes)
        log(f"    fold {k + 1}/{folds}: {len(te)} held-out fields in {len(set(groups[te]))} districts")
    return P


def metrics(y_true, y_pred, classes) -> dict:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

    present = [c for c in classes if c in set(y_true) | set(y_pred)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    return dict(
        n=int(len(y_true)), overall_accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=[c for c in classes if c in set(y_true)], average="macro",
                                zero_division=0)),
        kappa=float(cohen_kappa_score(y_true, y_pred)),
        per_class=[dict(crop=c, precision=float(a), recall=float(b), f1=float(d), support=int(e))
                   for c, a, b, d, e in zip(present, p, r, f, s)],
        confusion=dict(labels=present, matrix=confusion_matrix(y_true, y_pred, labels=present).tolist()),
    )


def conformal_threshold(P: np.ndarray, y_idx: np.ndarray, groups: np.ndarray, alpha=ALPHA, tau=TAU,
                        min_group=30) -> tuple[float, float]:
    """(marginal, region-robust) thresholds on the score s = 1 - p(true class)."""
    s = 1 - P[np.arange(len(y_idx)), y_idx]

    def q(v):
        n = len(v)
        return float(np.quantile(v, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))

    per = [q(s[groups == g]) for g in np.unique(groups) if (groups == g).sum() >= min_group]
    return q(s), float(np.quantile(per, tau))


def prediction_sets(P: np.ndarray, thr: float) -> np.ndarray:
    return (1 - P) <= thr


def coverage_report(P, y_idx, groups, thr, min_group=30) -> dict:
    S = prediction_sets(P, thr)
    hit = S[np.arange(len(y_idx)), y_idx]
    per = pd.Series(hit).groupby(groups).agg(["mean", "size"])
    per = per[per["size"] >= min_group]
    return dict(coverage=float(hit.mean()), mean_set_size=float(S.sum(1).mean()),
                districts=int(len(per)), districts_below_target=float((per["mean"] < 1 - ALPHA).mean()),
                worst_district_coverage=float(per["mean"].min()))


class _Novelty:
    """Distance of a field to the survey fields of its predicted crop (standardised PCA space,
    mean distance to the k nearest), with a per-crop threshold from held-out fields."""

    def __init__(self, k=10, n_comp=20):
        self.k, self.n_comp = k, n_comp

    def fit(self, F: pd.DataFrame, y: np.ndarray, oof_pred: np.ndarray, groups: np.ndarray):
        from sklearn.decomposition import PCA
        from sklearn.neighbors import NearestNeighbors
        from sklearn.preprocessing import StandardScaler

        A = np.nan_to_num(F.values)
        self.scaler = StandardScaler().fit(A)
        self.pca = PCA(self.n_comp, random_state=0).fit(self.scaler.transform(A))
        Z = self.pca.transform(self.scaler.transform(A))
        self.nn, self.thr = {}, {}
        for c in np.unique(y):
            self.nn[c] = NearestNeighbors(n_neighbors=self.k).fit(Z[y == c])
        # threshold: held-out-district fields predicted as c, distance to *other districts'* c fields
        for c in np.unique(y):
            d_all = []
            for g in np.unique(groups):
                te = (groups == g) & (oof_pred == c)
                ref = (groups != g) & (y == c)
                if te.sum() == 0 or ref.sum() <= self.k:
                    continue
                from sklearn.neighbors import NearestNeighbors as _NN

                d, _ = _NN(n_neighbors=self.k).fit(Z[ref]).kneighbors(Z[te])
                d_all.append(d.mean(1))
            d_all = np.concatenate(d_all) if d_all else np.array([np.inf])
            self.thr[c] = float(np.quantile(d_all, NOVELTY_Q))
        return self

    def score(self, F: pd.DataFrame, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = self.pca.transform(self.scaler.transform(np.nan_to_num(F.values)))
        dist = np.full(len(pred), np.nan)
        for c in np.unique(pred):
            m = pred == c
            d, _ = self.nn[c].kneighbors(Z[m])
            dist[m] = d.mean(1)
        thr = np.array([self.thr[c] for c in pred])
        return dist, dist / thr


@dataclass
class SeasonModel:
    season: str
    feature_set: str
    classes: list[str]
    model: object
    conformal_thr: float
    conformal_thr_marginal: float
    fallow_ndvi: float
    novelty: _Novelty
    report: dict = field(default_factory=dict)
    tempcnn: object = None

    def predict(self, X: np.ndarray) -> pd.DataFrame:
        F = engineer(X, self.feature_set)
        P = combined_proba(self.model, self.tempcnn, F, X, self.classes)
        pred = np.array(self.classes)[P.argmax(1)]
        S = prediction_sets(P, self.conformal_thr)
        S[np.arange(len(P)), P.argmax(1)] = True  # never return an empty set
        dist, rel = self.novelty.score(F, pred)
        pk = peak_ndvi(X)
        status = np.where(pk < self.fallow_ndvi, "not_cropped", np.where(rel > 1, "unfamiliar", "ok"))
        out = pd.DataFrame(P, columns=[f"p_{c}" for c in self.classes])
        out.insert(0, "crop", pred)
        out.insert(1, "confidence", P.max(1))
        out.insert(2, "set", ["|".join(np.array(self.classes)[s]) for s in S])
        out.insert(3, "set_size", S.sum(1))
        out.insert(4, "novelty", rel)
        out.insert(5, "peak_ndvi", pk)
        out.insert(6, "status", status)
        return out


def train_season(cache: Path, season: str, feature_set: str = "chlorophyll", local_district: str | None = None,
                 folds: int = 5, n_estimators: int = 250, seed: int = 0, ensemble: bool = True,
                 log=print) -> SeasonModel:
    X, y, meta = load_reference(cache, season, log)
    groups = meta["District"].astype(str).values
    classes = sorted(set(y))
    F = engineer(X, feature_set)
    ensemble = ensemble and _torch() is not None
    log(f"croptype[{season}]: {len(y)} surveyed fields, {len(classes)} crops, {len(set(groups))} districts, "
        f"{F.shape[1]} features ({feature_set}); model: LightGBM" + (" + TempCNN" if ensemble else
                                                                       " (PyTorch not installed: no TempCNN)"))
    P = grouped_oof(F, X, y, groups, classes, folds, seed, n_estimators, ensemble, log)
    y_idx = np.array([classes.index(c) for c in y])
    oof_pred = np.array(classes)[P.argmax(1)]
    rep = dict(season=season, feature_set=feature_set, classes=classes, n_train=int(len(y)),
               model="LightGBM + TempCNN ensemble" if ensemble else "LightGBM",
               class_counts=pd.Series(y).value_counts().to_dict(), districts=int(len(set(groups))),
               district_cv=metrics(y, oof_pred, classes))
    thr_m, thr_r = conformal_threshold(P, y_idx, groups)
    rep["conformal"] = dict(alpha=ALPHA, tau=TAU, threshold_marginal=thr_m, threshold_region_robust=thr_r,
                            marginal=coverage_report(P, y_idx, groups, thr_m),
                            region_robust=coverage_report(P, y_idx, groups, thr_r))
    log(f"croptype[{season}]: district-CV OA {rep['district_cv']['overall_accuracy']:.3f}, macro-F1 "
        f"{rep['district_cv']['macro_f1']:.3f}; conformal coverage {rep['conformal']['region_robust']['coverage']:.3f} "
        f"(set size {rep['conformal']['region_robust']['mean_set_size']:.2f})")

    if local_district and (groups == local_district).sum() >= 30:
        loc = groups == local_district
        m, cnn = fit_season_models(F[~loc], X[~loc], y[~loc], classes, seed, n_estimators, ensemble, log)
        Pl = combined_proba(m, cnn, F[loc], X[loc], classes)
        pl = np.array(classes)[Pl.argmax(1)]
        rep["local"] = dict(district=local_district, **metrics(y[loc], pl, classes),
                            set_coverage=float(prediction_sets(Pl, thr_r)[np.arange(loc.sum()), y_idx[loc]].mean()),
                            mean_set_size=float(prediction_sets(Pl, thr_r).sum(1).mean()),
                            true_shares=pd.Series(y[loc]).value_counts(normalize=True).round(4).to_dict(),
                            predicted_shares=pd.Series(pl).value_counts(normalize=True).round(4).to_dict())
        log(f"croptype[{season}]: leave-{local_district}-out OA {rep['local']['overall_accuracy']:.3f}, "
            f"macro-F1 {rep['local']['macro_f1']:.3f} on {loc.sum()} surveyed fields")

    fallow = float(np.quantile(peak_ndvi(X), FALLOW_Q))
    nov = _Novelty().fit(F, y, oof_pred, groups)
    model, cnn = fit_season_models(F, X, y, classes, seed, n_estimators, ensemble, log)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=F.columns)
    fam = imp.groupby(lambda c: c.split("_")[0]).sum().sort_values(ascending=False)
    rep["importance_by_variable"] = (fam / fam.sum()).round(4).to_dict()
    rep["fallow_peak_ndvi"] = fallow
    rep["novelty_thresholds"] = nov.thr
    rep["profiles"] = {c: np.median(X[y == c][:, :, IDX["NDVI"]], 0).round(4).tolist() for c in classes}
    rep["profiles_cire"] = {c: np.median(chlorophyll_indices({k: X[y == c][:, :, IDX[k]] for k in SPECTRAL})["CIre"], 0
                                           ).round(4).tolist() for c in classes}
    return SeasonModel(season, feature_set, classes, model, thr_r, thr_m, fallow, nov, rep, tempcnn=cnn)


def model_key(season, feature_set, n_estimators, local_district) -> str:
    ens = "tempcnn" if _torch() is not None else "lgbm"
    h = hashlib.sha1(json.dumps([season, feature_set, n_estimators, local_district, ens, 4]).encode()).hexdigest()[:10]
    return f"croptype_{season}_{feature_set}_{h}.joblib"


def get_model(cache: Path, season: str, feature_set="chlorophyll", local_district=None, n_estimators=250,
              log=print) -> SeasonModel:
    import joblib

    p = Path(cache) / "models" / model_key(season, feature_set, n_estimators, local_district)
    if p.exists():
        return joblib.load(p)
    m = train_season(cache, season, feature_set, local_district, n_estimators=n_estimators, log=log)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, p)
    return m
