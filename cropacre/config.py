"""Run configuration (YAML) for the pipeline and the dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class AOIConfig:
    name: str
    bbox: list[float]  # [min_lon, min_lat, max_lon, max_lat] (WGS84)
    description: str = ""
    district: Optional[str] = None  # survey district the AOI lies in (crop-type local accuracy check)


@dataclass
class SeasonConfig:
    start: str  # YYYY-MM-DD
    end: str  # YYYY-MM-DD
    max_scene_cloud: float = 60.0  # scene-level pre-filter (%)
    min_clear_fraction: float = 0.85  # AOI must be this clear (SCL) to keep a date
    resolution: float = 10.0  # output grid resolution (m)
    min_days_between: int = 8  # keep the clearest date per window of this many days


@dataclass
class BoundaryConfig:
    method: str = "watershed"  # watershed | slic | felzenszwalb
    upsample: int = 2  # work at resolution/upsample (10 m -> 5 m)
    use_ftw: bool = True  # fuse Fields-of-The-World boundary probability as a cue
    ftw_year: int = 2025
    ftw_weight: float = 0.3
    crop_ndvi_max: float = 0.45  # season max NDVI must exceed this to be cropland
    crop_ndvi_amplitude: float = 0.15  # seasonal NDVI range (annual crops vary)
    marker_min_distance_m: float = 20.0
    merge_profile_distance: float = 0.03  # RMS NDVI-profile difference allowed to merge (calibrate!)
    merge_edge_max: float = 0.30  # do not merge across boundaries stronger than this (calibrate!)
    min_field_m2: float = 800.0
    max_field_m2: float = 250_000.0
    simplify_m: float = 2.5


@dataclass
class CropConfig:
    target_crop: Optional[str] = None  # name of the VGreen target crop (label value)
    labels_path: Optional[str] = None  # GeoJSON/GPKG of VGreen ground-truth plots
    label_column: str = "crop"
    use_aef: bool = True  # AlphaEarth Foundations annual embeddings
    aef_year: Optional[int] = None
    regular_step_days: int = 10
    n_clusters: Optional[int] = None  # None -> chosen by silhouette
    spatial_block_m: float = 1000.0
    # crop-type identification (cropacre.crop.croptype), trained on the ADB/Ali et al. 2026 survey
    croptype: bool = True
    croptype_seasons: Optional[list[str]] = None  # e.g. ["rabi:2026", "kharif:2026"]; None -> from season dates
    croptype_feature_set: str = "chlorophyll"     # broadband | rededge | chlorophyll
    map_season: Optional[str] = None              # season whose crop map defines the acreage strata
    min_stratum_share: float = 0.03               # crops below this share of mapped area join "Other" stratum
    reference_cache: str = "data_cache"


@dataclass
class SupplyConfig:
    # Everything here must come from VGreen; nothing is assumed by the code.
    crop_name: Optional[str] = None
    days_emergence_to_harvest_min: Optional[int] = None
    days_emergence_to_harvest_max: Optional[int] = None
    yield_per_acre_low: Optional[float] = None
    yield_per_acre_high: Optional[float] = None
    yield_unit: str = "maund"  # 1 maund = 40 kg in Pakistan; confirm unit with VGreen


@dataclass
class RunConfig:
    aoi: AOIConfig
    season: SeasonConfig
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    supply: SupplyConfig = field(default_factory=SupplyConfig)
    output_dir: str = "runs"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.aoi.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return RunConfig(
        aoi=AOIConfig(**raw["aoi"]),
        season=SeasonConfig(**raw["season"]),
        boundary=BoundaryConfig(**raw.get("boundary", {})),
        crop=CropConfig(**raw.get("crop", {})),
        supply=SupplyConfig(**raw.get("supply", {})),
        output_dir=raw.get("output_dir", "runs"),
    )
