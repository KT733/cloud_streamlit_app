import pandas as pd
import pytest
from utils.model_manager import load_model, predict

# === Shared test input features ===
# This is a representative feature vector expected by the models
test_features = {
    "log_entropy": 5.5,
    "IR_norm_range": 0.3,
    "entropy_x_contrast": 1
}
input_df = pd.DataFrame([test_features])

# === Test for RandomForest model ===

def test_load_rf_model():
    """
    Test that the RandomForest model loads successfully.
    """
    try:
        model = load_model("tests/sample_rf_model.pkl")
        assert model is not None
    except Exception as e:
        pytest.fail(f"Failed to load RandomForest model: {e}")

def test_predict_rf_model():
    """
    Test that prediction using the RandomForest model returns a result.
    """
    try:
        model = load_model("tests/sample_rf_model.pkl")
        result = predict(model, input_df)
        assert result is not None
    except Exception as e:
        pytest.fail(f"Prediction with RandomForest model failed: {e}")

# === Test for XGBoost model ===

def test_load_xgb_model():
    """
    Test that the XGBoost model loads successfully.
    """
    try:
        model = load_model("tests/sample_xgb_model.pkl")
        assert model is not None
    except Exception as e:
        pytest.fail(f"Failed to load XGBoost model: {e}")

def test_predict_xgb_model():
    """
    Test that prediction using the XGBoost model returns a result.
    """
    try:
        model = load_model("tests/sample_xgb_model.pkl")
        result = predict(model, input_df)
        assert result is not None
    except Exception as e:
        pytest.fail(f"Prediction with XGBoost model failed: {e}")
