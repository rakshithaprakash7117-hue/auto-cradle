import numpy as np
import sounddevice as sd
import librosa
import joblib
import time
import pandas as pd
from pathlib import Path
from collections import deque

# ── Tuning knobs ──────────────────────────────────────────────────────────────
SILENCE_RMS_THRESH = 0.001   # raise if false positives on background noise
CRY_ON_THRESH      = 0.55    # probability needed to flip state → CRY
CRY_OFF_THRESH     = 0.25    # probability needed to flip state → NONCRY
VOTE_WINDOW        = 7       # smooth over this many recent predictions (majority vote)
SR                 = 22050
CHUNK_SEC          = 4
HOP_SEC            = 1       # new prediction every 1 second
N_MFCC             = 13
CRY_HOLD_SEC       = 5       # stay in CRY state for at least this long
# ─────────────────────────────────────────────────────────────────────────────

MODEL_PATH = Path("svm_model.joblib")


def load_model(path: Path):
    obj = joblib.load(path)
    if isinstance(obj, dict):
        pipeline     = obj.get("pipeline") or obj.get("model") or obj.get("clf")
        feature_cols = obj.get("feature_cols")
        scaler       = obj.get("scaler")
    else:
        pipeline     = obj
        feature_cols = None
        scaler       = None

    if feature_cols is None:
        df = pd.read_csv("dataset/features.csv")
        feature_cols = [c for c in df.columns if c not in ("file", "label")]

    return pipeline, scaler, feature_cols


def extract_features(y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, float]:
    y = y.astype(np.float32)
    target_len = CHUNK_SEC * sr
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    rms      = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))
    rms_std  = float(np.std(rms))

    zcr      = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std  = float(np.std(zcr))

    mfcc       = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds  = np.std(mfcc, axis=1)

    feat = [rms_mean, rms_std, zcr_mean, zcr_std]
    for i in range(N_MFCC):
        feat.extend([float(mfcc_means[i]), float(mfcc_stds[i])])

    return np.array(feat, dtype=np.float32).reshape(1, -1), rms_mean


def predict(X_raw: np.ndarray, feature_cols, pipeline, scaler) -> tuple[int, float]:
    X_df = pd.DataFrame(X_raw, columns=feature_cols)

    if scaler is not None:
        X_scaled = scaler.transform(X_df)
        X_in     = pd.DataFrame(X_scaled, columns=feature_cols)
    else:
        X_in = X_df

    if hasattr(pipeline, "predict_proba"):
        p_cry = float(pipeline.predict_proba(X_in)[0][1])
        label = int(p_cry >= 0.5)
    else:
        label = int(pipeline.predict(X_in)[0])
        p_cry = float(label)

    return label, p_cry


def main():
    print(f"Loading model from {MODEL_PATH} …")
    pipeline, scaler, feature_cols = load_model(MODEL_PATH)
    print(f"Features: {feature_cols}\n")
    print(f"Recording {CHUNK_SEC}s chunks every {HOP_SEC}s. Ctrl+C to stop.\n")

    state          = 0                         # 0 = quiet, 1 = crying
    cry_hold_until = 0.0                       # ← lives here, NOT inside callback
    vote_buf       = deque(maxlen=VOTE_WINDOW)
    hop_samples    = int(HOP_SEC * SR)
    chunk_samples  = int(CHUNK_SEC * SR)
    ring           = np.zeros(chunk_samples, dtype=np.float32)

    def audio_callback(indata, frames, time_info, status):
        nonlocal ring, state, cry_hold_until   # ← cry_hold_until is nonlocal now

        chunk = indata[:, 0].astype(np.float32)
        ring  = np.roll(ring, -len(chunk))
        ring[-len(chunk):] = chunk

        X_raw, rms_mean = extract_features(ring, SR)

        # ── Silence gate ──────────────────────────────────────────────────
        if rms_mean < SILENCE_RMS_THRESH:
            print(f"[silence] rms={rms_mean:.4f} | state={state}")
            return

        label, p_cry = predict(X_raw, feature_cols, pipeline, scaler)

        # ── Majority-vote smoothing ───────────────────────────────────────
        vote_buf.append(label)
        voted = int(sum(vote_buf) > len(vote_buf) / 2)

        now = time.time()

        # ── Hysteresis state machine (single block) ───────────────────────
        if state == 0 and p_cry >= CRY_ON_THRESH and voted == 1:
            state          = 1
            cry_hold_until = now + CRY_HOLD_SEC
            print(f"🚨 CRY DETECTED   | p={p_cry:.2f} rms={rms_mean:.4f}")

        elif state == 1 and p_cry <= CRY_OFF_THRESH and voted == 0:
            if now >= cry_hold_until:
                state = 0
                print(f"✅ cry stopped     | p={p_cry:.2f} rms={rms_mean:.4f}")
            else:
                print(f"[holding cry]  | p={p_cry:.2f} rms={rms_mean:.4f} hold_left={cry_hold_until - now:.1f}s")

        else:
            status_str = "CRY" if state else "quiet"
            print(f"[{status_str:5s}] p={p_cry:.2f} vote={voted} rms={rms_mean:.4f}")

    with sd.InputStream(
        samplerate=SR,
        channels=1,
        dtype="float32",
        blocksize=hop_samples,
        callback=audio_callback,
    ):
        print("🎤 Streaming … (Ctrl+C to quit)\n")
        try:
            while True:
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()