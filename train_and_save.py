import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from joblib import dump

CSV_PATH = "dataset/features.csv"
MODEL_PATH = "svm_model.joblib"
CHUNK_SEC = 4  # match whatever length your training clips are

df = pd.read_csv(CSV_PATH)

X = df.drop(columns=["file", "label"])
y = df["label"]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True))
])

from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring="f1")
print(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")

model.fit(X, y)
dump(model, MODEL_PATH)

print(f"✅ Saved model to: {MODEL_PATH}")
