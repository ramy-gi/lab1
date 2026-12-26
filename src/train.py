
import pickle
import mlflow
import mlflow.xgboost

from pathlib import Path
from xgboost import XGBRegressor

from data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


def train_and_save_model():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = load_and_split_data()

    # 1. Configure MLflow tracking
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("California_Housing_XGBoost")

    # 2. Start MLflow run
    with mlflow.start_run():

        print("Training XGBoost Regressor...")

        # 3. Define parameters
        params = {"n_estimators": 100, "max_depth": 3}

        # 4. Log parameters
        mlflow.log_params(params)

        model = XGBRegressor(**params)
        model.fit(X_train, y_train)

        score = model.score(X_test, y_test)
        print(f"Model R2 Score: {score:.4f}")

        # 5. Log metric
        mlflow.log_metric("r2_score", score)

        # 6. Log model in MLflow
        mlflow.xgboost.log_model(model, artifact_path="models")

        # 7. Keep the existing model.pkl file
        path = ARTIFACT_DIR / "model.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)

        print("Modèle enregistré :", path)


if __name__ == "__main__":
    train_and_save_model()
