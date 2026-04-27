import os
from pathlib import Path


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "iris-classification")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "iris-random-forest")

MODEL_DIR = Path("models")
LOCAL_MODEL_PATH = MODEL_DIR / "iris_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2