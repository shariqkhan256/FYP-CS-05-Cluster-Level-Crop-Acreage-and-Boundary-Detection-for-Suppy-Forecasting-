"""Module 1c - Boundary accuracy against reference field polygons.

Metrics follow the FTW benchmark / Indian-Punjab FTW validation so results are
comparable with the literature:
  * pixel IoU of the field-extent mask (semantic)
  * object level: for every reference field, the IoU with its best-matching
    predicted field; detection rate = share of reference fields with IoU >= 0.5;
    mean IoU (mIoU) over reference fields
  * over-segmentation: mean number of predicted fields that each reference field
    is split into (>= 10 % of the predicted field inside the reference)
  * under-segmentation: share of predicted fields covering > 1 reference field
Reference polygons: VGreen ground-truth plots, or fields digitised in QGIS on
drone / high-resolution imagery (supervisor meeting 02: juniors' drone images).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd


def evaluate_boundaries(pred: gpd.GeoDataFrame, ref: gpd.GeoDataFrame, iou_thr: float = 0.5) -> dict:
    ref = ref.to_crs(pred.crs).reset_index(drop=True)
    pred = pred.reset_index(drop=True)
    ref_union = ref.geometry.union_all()
    region = ref_union.envelope.buffer(0)
    pred_in = pred[pred.intersects(region)]
    pred_union = pred_in.geometry.union_all().intersection(region)
    inter = pred_union.intersection(ref_union).area
    union = pred_union.union(ref_union).area
    pixel_iou = inter / union if union > 0 else np.nan

    sidx = pred.sindex
    rows = []
    for i, r in ref.iterrows():
        cand = pred.iloc[sidx.query(r.geometry, predicate="intersects")]
        if cand.empty:
            rows.append(dict(ref=i, best_iou=0.0, n_split=0))
            continue
        ov = cand.geometry.intersection(r.geometry).area
        ious = ov / cand.geometry.union(r.geometry).area
        n_split = int(((ov / cand.geometry.area) >= 0.10).sum())
        rows.append(dict(ref=i, best_iou=float(ious.max()), n_split=n_split))
    per_ref = pd.DataFrame(rows)

    ridx = ref.sindex
    under = []
    for _, p in pred_in.iterrows():
        cand = ref.iloc[ridx.query(p.geometry, predicate="intersects")]
        covered = (cand.geometry.intersection(p.geometry).area / cand.geometry.area) >= 0.5
        under.append(int(covered.sum()) > 1)

    return dict(
        n_reference=len(ref),
        n_predicted_in_region=len(pred_in),
        pixel_iou=float(pixel_iou),
        object_miou=float(per_ref.best_iou.mean()),
        detection_rate=float((per_ref.best_iou >= iou_thr).mean()),
        mean_split=float(per_ref.n_split[per_ref.n_split > 0].mean()) if (per_ref.n_split > 0).any() else np.nan,
        under_segmented_share=float(np.mean(under)) if under else np.nan,
        per_reference=per_ref,
    )
