from pathlib import Path
from sklearn.datasets import fetch_california_housing

out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)
df = fetch_california_housing(as_frame=True).frame
df.to_csv(out / "california_housing_raw.csv", index=False)
print("Dataset généré :", df.shape)
