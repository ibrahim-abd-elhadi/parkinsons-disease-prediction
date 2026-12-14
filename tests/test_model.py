import sys
from pathlib import Path

import joblib
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from parkinsons.data import load_dataset  # noqa: E402

MODEL = ROOT / "models" / "model.joblib"


@pytest.fixture(scope="module")
def bundle():
    if not MODEL.exists():
        pytest.skip("model not trained yet: run python src/parkinsons/train.py")
    return joblib.load(MODEL)


def test_bundle_contents(bundle):
    assert {"model", "features", "threshold"} <= set(bundle)
    assert 0 < bundle["threshold"] < 1


def test_predictions_are_probabilities(bundle):
    X, _ = load_dataset()
    proba = bundle["model"].predict_proba(X[bundle["features"]].head(50))[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_separates_classes(bundle):
    X, y = load_dataset()
    proba = bundle["model"].predict_proba(X[bundle["features"]])[:, 1]
    assert roc_auc_score(y, proba) > 0.9


def test_higher_updrs_increases_risk(bundle):
    X, _ = load_dataset()
    row = X[bundle["features"]].iloc[[0]].copy()
    low, high = row.copy(), row.copy()
    low["UPDRS"], high["UPDRS"] = 10.0, 180.0
    p_low = bundle["model"].predict_proba(low)[0, 1]
    p_high = bundle["model"].predict_proba(high)[0, 1]
    assert p_high > p_low
