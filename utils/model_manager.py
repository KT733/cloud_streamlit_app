import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from utils.logger import get_logger

logger = get_logger()
model_cache = {}

def load_model(path: str) -> BaseEstimator | None:
    """
    Loads a machine learning model from a given path using joblib.

    Caches the model in memory to avoid repeated disk I/O.

    Args:
        path (str): The file path to the serialized model (.pkl).

    Returns:
        BaseEstimator | None: The loaded model, or None if loading fails.
    """
    if path in model_cache:
        logger.info(f"Using cached model for path: {path}")
        return model_cache[path]

    try:
        model = joblib.load(path)
        model_cache[path] = model
        logger.info(f"Model loaded successfully from: {path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model from {path}: {e}")
        return None

def predict(model: BaseEstimator, input_df: pd.DataFrame) -> pd.Series | None:
    """
    Generates predictions from a given model on the input DataFrame.

    Args:
        model (BaseEstimator): Trained scikit-learn-compatible model.
        input_df (pd.DataFrame): Input features for prediction.

    Returns:
        pd.Series | None: Predictions as a pandas Series or None if prediction fails.
    """
    try:
        predictions = model.predict(input_df)
        logger.info("Prediction completed successfully.")
        return pd.Series(predictions)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return None