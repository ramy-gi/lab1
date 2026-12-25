import pickle
from pathlib import Path

from xgboost import XGBRegressor

from data_prep import load_and_split_data

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def train_and_save_model():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = load_and_split_data()

    model = XGBRegressor(n_estimators=100, max_depth=3)
    model.fit(X_train, y_train)
    print(f"R2 sur le test : {model.score(X_test, y_test):.4f}")

    path = ARTIFACT_DIR / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print("Modèle enregistré :", path)


if __name__ == "__main__":
    train_and_save_model()
