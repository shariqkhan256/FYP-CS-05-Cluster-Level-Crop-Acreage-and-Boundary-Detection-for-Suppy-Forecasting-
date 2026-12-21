"""The field-check sheet: sample points, what staff saw on the ground, and the map classes (strata) behind them.

One file per area holds the answers, `reference_sample_filled.csv`. Visit mode writes to it after every point,
so a dropped connection or a closed tab loses nothing; an uploaded sheet is merged into it by sample_id. The
acreage estimate reads only this file: corrected acres always come from real ground checks.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from viz import CROP_COLORS, LETTERS, OTHER_COLOR, OTHER_LABEL, OUTSIDE_COLOR, UNASSIGNED, group_color

FILLED = "reference_sample_filled.csv"
ANSWER_COLS = ["reference_crop", "visit_note", "checked_at"]


def stratum_name(s: str) -> str:
    if s.startswith("cluster_") and s[8:].lstrip("-").isdigit():
        i = int(s[8:])
        return f"Group {LETTERS[i]}" if 0 <= i < len(LETTERS) else s
    return {"non_field": "Outside fields"}.get(s, s)


def stratum_color(s: str) -> str:
    if s.startswith("cluster_") and s[8:].lstrip("-").isdigit():
        return group_color(int(s[8:]))
    if s in CROP_COLORS:
        return CROP_COLORS[s]
    return {OTHER_LABEL: OTHER_COLOR, "non_field": OUTSIDE_COLOR}.get(s, UNASSIGNED)


def stratum_key(fields: pd.DataFrame) -> pd.Series:
    """Same rule as cropacre.pipeline.strata_for: crop map if the croptype stage ran, else growth groups."""
    if "predicted_crop" in fields and fields["predicted_crop"].notna().any():
        return fields["predicted_crop"].fillna("unclassified").astype(str)
    return "cluster_" + fields["cluster"].fillna(-1).astype(int).astype(str)


def load_sheet(rd: Path) -> pd.DataFrame | None:
    """The sample with every answer recorded so far (None when no sample has been drawn)."""
    base = rd / "reference_sample.csv"
    if not base.exists():
        return None
    s = pd.read_csv(base)
    s = s.drop(columns=[c for c in ANSWER_COLS if c in s])
    if (rd / FILLED).exists():
        f = pd.read_csv(rd / FILLED)
        s = s.merge(f[["sample_id"] + [c for c in ANSWER_COLS if c in f]], on="sample_id", how="left")
    for c in ANSWER_COLS:
        if c not in s:
            s[c] = pd.NA
    s["reference_crop"] = s["reference_crop"].astype("string").str.strip().replace("", pd.NA)
    s["stratum_name"] = s["stratum"].map(stratum_name)
    return s


def checked(sheet: pd.DataFrame) -> pd.Series:
    return sheet["reference_crop"].notna()


def _write(rd: Path, sheet: pd.DataFrame) -> None:
    out = sheet.drop(columns=["stratum_name"], errors="ignore")
    tmp = rd / (FILLED + ".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(rd / FILLED)


def save_answer(rd: Path, sample_id: int, crop: str | None, note: str = "") -> None:
    sheet = load_sheet(rd)
    i = sheet.index[sheet.sample_id == sample_id]
    sheet.loc[i, "reference_crop"] = crop or pd.NA
    sheet.loc[i, "visit_note"] = note.strip() or pd.NA
    sheet.loc[i, "checked_at"] = datetime.now().strftime("%Y-%m-%d %H:%M") if crop else pd.NA
    _write(rd, sheet)


def merge_upload(rd: Path, up: pd.DataFrame) -> tuple[int, int]:
    """Merge an uploaded sheet's answers by sample_id; the map class (stratum) of each point is never taken from
    the upload. Returns (answers taken, answers already there that changed)."""
    sheet = load_sheet(rd)
    up = up[["sample_id", "reference_crop"] + [c for c in ("visit_note",) if c in up]].copy()
    up["reference_crop"] = up["reference_crop"].astype("string").str.strip().replace("", pd.NA)
    up = up[up.reference_crop.notna()]
    m = sheet.merge(up, on="sample_id", how="left", suffixes=("", "_new"))
    new = m["reference_crop_new"].notna()
    changed = int((new & m["reference_crop"].notna() & (m["reference_crop"] != m["reference_crop_new"])).sum())
    sheet.loc[new.values, "reference_crop"] = m.loc[new, "reference_crop_new"].values
    if "visit_note_new" in m:
        sheet.loc[new.values, "visit_note"] = m.loc[new, "visit_note_new"].values
    sheet.loc[new.values, "checked_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    _write(rd, sheet)
    return int(new.sum()), changed


def crop_choices(strata: list[str], season_classes: list[str] | None) -> list[str]:
    """What staff can record: the map's crops, the season's surveyed crops, then 'Other or not cropped'."""
    crops = [s for s in strata if s in CROP_COLORS]
    crops += [c for c in (season_classes or sorted(CROP_COLORS)) if c not in crops]
    return crops + [OTHER_LABEL]
