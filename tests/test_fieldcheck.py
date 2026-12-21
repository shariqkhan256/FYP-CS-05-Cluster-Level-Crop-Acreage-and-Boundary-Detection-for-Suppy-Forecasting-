"""Field-check sheet (app/fieldcheck.py): visit-mode answers and uploaded sheets end up in one file, and the map
class of a point can never be changed by an upload."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import fieldcheck as fc  # noqa: E402


def _sample(rd: Path) -> None:
    pd.DataFrame({"sample_id": [1, 2, 3, 4], "stratum": ["Rice", "Rice", "Cotton", "non_field"],
                  "field_id": [10, 11, 12, None], "lon": [71.5] * 4, "lat": [32.6] * 4,
                  "reference_crop": [None] * 4}).to_csv(rd / "reference_sample.csv", index=False)


def test_no_sample(tmp_path):
    assert fc.load_sheet(tmp_path) is None


def test_visit_answers_are_saved_and_cleared(tmp_path):
    _sample(tmp_path)
    assert not fc.checked(fc.load_sheet(tmp_path)).any()
    fc.save_answer(tmp_path, 2, "Cotton", " gram at the edge ")
    s = fc.load_sheet(tmp_path)
    assert fc.checked(s).tolist() == [False, True, False, False]
    r = s.set_index("sample_id").loc[2]
    assert r.reference_crop == "Cotton" and r.visit_note == "gram at the edge" and pd.notna(r.checked_at)
    assert r.stratum_name == "Rice"
    fc.save_answer(tmp_path, 2, None)
    assert not fc.checked(fc.load_sheet(tmp_path)).any()


def test_upload_merges_by_id_and_keeps_map_class(tmp_path):
    _sample(tmp_path)
    fc.save_answer(tmp_path, 1, "Rice")
    up = pd.DataFrame({"sample_id": [1, 3, 4], "stratum": ["Wheat", "Wheat", "Wheat"],
                       "reference_crop": ["Maize", " Cotton ", ""]})
    taken, changed = fc.merge_upload(tmp_path, up)
    assert (taken, changed) == (2, 1)
    s = fc.load_sheet(tmp_path).set_index("sample_id")
    assert s.loc[1, "reference_crop"] == "Maize"          # the upload replaces the earlier answer
    assert pd.isna(s.loc[2, "reference_crop"])
    assert s.loc[3, "reference_crop"] == "Cotton"         # trimmed
    assert s.stratum.tolist() == ["Rice", "Rice", "Cotton", "non_field"]   # never taken from the upload
    assert pd.isna(s.loc[4, "reference_crop"])                            # blank answers are not answers


def test_names_and_choices():
    assert fc.stratum_name("cluster_1") == "Group B" and fc.stratum_name("non_field") == "Outside fields"
    ch = fc.crop_choices(["Rice", "Cotton", "Other or not cropped", "non_field"], ["Rice", "Cotton", "Maize"])
    assert ch == ["Rice", "Cotton", "Maize", "Other or not cropped"]
