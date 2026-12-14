import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parkinsons.data import ENGINEERED_FEATURES, FEATURES, TARGET, add_features, load_dataset, load_raw  # noqa: E402


def test_raw_data_is_clean():
    df = load_raw()
    assert len(df) == 2105
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET].unique()) == {0, 1}


def test_load_dataset_shapes():
    X, y = load_dataset()
    assert list(X.columns) == FEATURES
    assert len(X) == len(y)


def test_engineered_features():
    row = pd.DataFrame([{
        "SystolicBP": 145, "DiastolicBP": 80, "CholesterolTotal": 190,
        "Tremor": 1, "Rigidity": 1, "Bradykinesia": 0, "PosturalInstability": 1,
        "SpeechProblems": 0, "SleepDisorders": 1, "Constipation": 1,
    }])
    out = add_features(row).iloc[0]
    assert out["HighBP"] == 1
    assert out["HighCholesterol"] == 0
    assert out["MotorSymptomCount"] == 3
    assert out["NonMotorSymptomCount"] == 2
    assert set(ENGINEERED_FEATURES) <= set(out.index)


def test_add_features_does_not_mutate_input():
    X, _ = load_dataset()
    raw = load_raw().head()
    before = raw.copy()
    add_features(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_missing_column_raises(tmp_path):
    df = load_raw().drop(columns=["UPDRS"])
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="UPDRS"):
        load_raw(path)
