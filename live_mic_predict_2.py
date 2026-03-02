import numpy as np
import sounddevice as sd
import librosa
import joblib
import time
import pandas as pd
from pathlib import Path

SILENCE_RMS_THRESH = 0.003    # tune: raise if too sensitive, lower if misses
CRY_ON_THRESH = 0.55          # require this prob to switch ON
CRY_OFF_THRESH = 0.35         # require below this to switch OFF


MODEL_PATH = Path("svm_model.joblib")
obj = joblib.load(MODEL_PATH)

scaler = None

if isinstance(obj, dict):
    # handle different bundle styles
    pipeline = obj.get("pipeline") or obj.get("model") or obj.get("clf") or obj
    feature_cols = obj.get("feature_cols")
    scaler = obj.get("scaler")  # might be None
else:
    pipeline = obj
    feature_cols = None

if feature_cols is None:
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

    return np.array(feat, dtype=np.float32).reshape(1, -1), rms_mean


def main():
    print("Loaded model:", MODEL_PATH)
    print("Recording 5s chunks. Press Ctrl+C to stop.\n")

    while True:
        print("🎤 Listening...")
        audio = sd.rec(int(DURATION_SEC * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()

        y = audio.flatten()
        X = extract_features_from_audio(y, SR)

        X_live = pd.DataFrame(X, columns=feature_cols)

        # If you saved scaler separately, apply it here
        if scaler is not None:
            X_live = scaler.transform(X_live)  # returns numpy array

        # X is (1, 30) numpy array
        X_live = pd.DataFrame(X, columns=feature_cols)

        pred = int(pipeline.predict(X_live)[0])

        if hasattr(pipeline, "predict_proba"):
            p_cry = float(pipeline.predict_proba(X_live)[0][1])
            print(f"Prediction: CRY={pred} | cry_prob={p_cry:.2f}\n")
        else:
            print(f"Prediction: CRY={pred}\n")

        time.sleep(0.2)


state = 0  # 0=noncry, 1=cry

while True:
    audio = sd.rec(int(DURATION_SEC * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    y = audio.flatten()

    X, rms_mean = extract_features_from_audio(y, SR)

    # Silence gate: if too quiet, don't change state
    if rms_mean < SILENCE_RMS_THRESH:
        print(f"Silence (rms={rms_mean:.4f}) | holding state={state}\n")
        time.sleep(0.2)
        continue

    X_live = pd.DataFrame(X, columns=feature_cols)
    if scaler is not None:
        X_live = scaler.transform(X_live)

    if hasattr(pipeline, "predict_proba"):
        p_cry = float(pipeline.predict_proba(X_live)[0][1])

        # hysteresis
        if state == 0 and p_cry >= CRY_ON_THRESH:
            state = 1
        elif state == 1 and p_cry <= CRY_OFF_THRESH:
            state = 0

        print(f"Prediction: CRY={state} | cry_prob={p_cry:.2f} | rms={rms_mean:.4f}\n")
    else:
        # fallback: raw predict
        pred = int(pipeline.predict(X_live)[0])
        state = pred
        print(f"Prediction: CRY={state} | rms={rms_mean:.4f}\n")

    time.sleep(0.2)


if __name__ == "__main__":
    main()
