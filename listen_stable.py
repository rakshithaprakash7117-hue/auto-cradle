import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from joblib import dump

CSV_PATH = "dataset/features.csv"
MODEL_PATH = "svm_model.joblib"

df = pd.read_csv(CSV_PATH)

X = df.drop(columns=["file", "label"])
y = df["label"]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True))
])

model.fit(X, y)
dump(model, MODEL_PATH)

print(f"✅ Saved model to: {MODEL_PATH}")
