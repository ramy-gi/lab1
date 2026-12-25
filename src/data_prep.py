from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"


def load_and_split_data():
    """Charge, découpe, puis normalise sans fuite de données."""
    df = pd.read_csv(DATA_PATH)
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # Découper AVANT de normaliser
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_test = X_train.copy(), X_test.copy()

    # fit sur le train uniquement, transform sur le test
    cols = ["MedInc", "HouseAge"]
    scaler = StandardScaler()
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])
    return X_train, X_test, y_train, y_test
