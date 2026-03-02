import numpy as np
import sounddevice as sd
import librosa
import joblib
import time
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("svm_model.joblib")

obj = joblib.load(MODEL_PATH)

# If you saved a dict bundle: {"model": pipeline, "feature_cols": [...]}
if isinstance(obj, dict):
    pipeline = obj["model"]
    feature_cols = obj["feature_cols"]
# If you saved ONLY the pipeline
else:
    pipeline = obj
    df = pd.read_csv("dataset/features.csv")
    feature_cols = [c for c in df.columns if c not in ("file", "label")]

SR = 16000
DURATION_SEC = 5


def extract_features_from_audio(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    30 features:
    - rms_mean, rms_std (2)
    - zcr_mean, zcr_std (2)
    - mfcc1..mfcc13 mean & std (26)
    Total = 30
    """
    y = y.astype(np.float32)

    target_len = DURATION_SEC * sr
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std = float(np.std(zcr))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds = np.std(mfcc, axis=1)

    feat = [rms_mean, rms_std, zcr_mean, zcr_std]
    for i in range(13):
        feat.append(float(mfcc_means[i]))
        feat.append(float(mfcc_stds[i]))

    return np.array(feat, dtype=np.float32).reshape(1, -1)


def main():
    print("Loaded model:", MODEL_PATH)
    print("Recording 5s chunks. Press Ctrl+C to stop.\n")

    while True:
        print("🎤 Listening...")
        audio = sd.rec(int(DURATION_SEC * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()

        y = audio.flatten()
        X = extract_features_from_audio(y, SR)

        pred = int(pipeline.predict(X)[0])

        if hasattr(pipeline, "predict_proba"):
            p_cry = float(pipeline.predict_proba(X)[0][1])
            print(f"Prediction: CRY={pred} | cry_prob={p_cry:.2f}\n")
        else:
            print(f"Prediction: CRY={pred}\n")

        time.sleep(0.2)


if __name__ == "__main__":
    main()
