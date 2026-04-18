import streamlit as st
import yaml
import pandas as pd
import numpy as np
from utils.s3_handler import list_models, download_model
from utils.model_manager import load_model, predict

# === Load config ===
@st.cache_resource
def load_config(path="config.yaml"):
    """
    Load the application configuration file.

    Args:
        path (str): Path to the config YAML file.

    Returns:
        dict: Parsed configuration dictionary.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)

config = load_config()
BUCKET = config["s3"]["bucket"]
PREFIX = config["s3"]["prefix"]
LOCAL_DIR = config["s3"]["local_dir"]

st.title("Cloud Prediction App")

# === List Models from S3 ===
@st.cache_data
def get_available_models():
    """
    Fetch a list of available model keys from the S3 bucket.

    Returns:
        list[str]: List of model file keys.
    """
    return list_models(BUCKET, PREFIX)

models = get_available_models()
model_key = st.selectbox("Choose a model version", models)

# === Model Download and Load ===
if model_key:
    local_path = download_model(BUCKET, model_key, LOCAL_DIR + model_key.split("/")[-1])
    model = load_model(local_path)

    if model:
        st.success(f"Loaded model: {model_key}")

        # === User Inputs ===
        visible_entropy = st.slider("Visible Entropy", 0.0, 1.0, 0.5)
        visible_contrast = st.slider("Visible Contrast", 0.0, 3000.0, 500.0)
        ir_max = st.slider("IR Max", -100.0, 250.0, 100.0)
        ir_min = st.slider("IR Min", -100.0, 250.0, 80.0)
        ir_mean = st.slider("IR Mean", -100.0, 250.0, 100.0)

        if ir_min >= ir_max:
            st.warning("IR Min should be less than IR Max.")

        # === Feature Engineering ===
        features = {
            "log_entropy": np.log(visible_entropy + 1e-6),
            "IR_norm_range": (ir_max - ir_min) / (ir_mean + 1e-6),
            "entropy_x_contrast": visible_entropy * visible_contrast
        }

        st.write("Processed Features for Prediction:", features)

        # === Prediction ===
        input_df = pd.DataFrame([features])
        if st.button("Predict"):
            result = predict(model, input_df)
            st.write("Predicted Class:", result)
    else:
        st.error("Failed to load model.")