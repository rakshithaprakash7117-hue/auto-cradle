import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

df = pd.read_csv("dataset/features.csv")
feature_cols = [c for c in df.columns if c not in ("file", "label")]

# Separate features and label
X = df.drop(columns=["file", "label"])
y = df["label"]

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (VERY important for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create SVM model (enable probabilities)
model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)

# Train model
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# ✅ Save everything you need for live prediction
joblib.dump(
    {"model": model, "scaler": scaler, "feature_cols": feature_cols},
    "svm_bundle.joblib"
)
print("Saved model + scaler + feature_cols:", len(feature_cols))

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
