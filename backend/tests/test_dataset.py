"""Dataset indexing and patient-level split tests (synthetic filenames, no clinical data)."""
import pandas as pd
import pytest

from training.dataset import PATTERN, assert_no_leakage, index_images, patient_split


def test_filename_pattern():
    m = PATTERN.match("001_F_GA41_BW2905_PA44_DG11_PF0_D1_S01_6.jpg")
    assert m and m["patient"] == "001" and m["dg"] == "11" and m["series"] == "01"
    assert PATTERN.match("001_F_GA41_BW2905_PA44_DG2_PF0_RC3_S01_1.jpg")  # README variant
    assert not PATTERN.match("random.jpg")


def test_index_and_split(tmp_path):
    for pid in range(1, 41):
        dg = 0 if pid % 2 else 4
        for n in range(3):
            (tmp_path / f"{pid:03d}_M_GA28_BW1000_PA34_DG{dg}_PF0_D2_S01_{n}.jpg").write_bytes(b"x")
    (tmp_path / "041_M_GA28_BW1000_PA34_DG11_PF0_D2_S01_1.jpg").write_bytes(b"x")  # excluded code
    df = index_images(str(tmp_path))
    assert len(df) == 120 and set(df.label) == {0, 1}
    out = patient_split(df, 0.15, 0.15, seed=0)
    assert set(out.split) == {"train", "val", "test"}
    assert out.groupby("patient").split.nunique().max() == 1
    out2 = patient_split(df, 0.15, 0.15, seed=0)
    pd.testing.assert_series_equal(out.split, out2.split)  # reproducible


def test_leakage_detected():
    df = pd.DataFrame({"patient": [1, 1, 2], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError):
        assert_no_leakage(df)
