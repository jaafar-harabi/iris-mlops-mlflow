import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import (
    EXPERIMENT_NAME,
    LOCAL_MODEL_PATH,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
)
from src.data import load_training_data


def train(n_estimators: int, max_depth: int | None):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_training_data()

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average="macro")
        recall = recall_score(y_test, predictions, average="macro")
        f1 = f1_score(y_test, predictions, average="macro")

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", RANDOM_STATE)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision_macro", precision)
        mlflow.log_metric("recall_macro", recall)
        mlflow.log_metric("f1_macro", f1)

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, LOCAL_MODEL_PATH)

        mlflow.log_artifact(str(LOCAL_MODEL_PATH), artifact_path="model_artifacts")

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        print("Training completed")
        print(f"Run ID: {run.info.run_id}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1 macro: {f1:.4f}")
        print(f"Model saved locally to: {LOCAL_MODEL_PATH}")

        return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)

    args = parser.parse_args()

    train(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )