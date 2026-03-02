from pathlib import Path
import numpy as np
import pandas as pd
import librosa

BASE = Path("dataset")
CRY_DIR = BASE / "cry_wav"
NON_DIR = BASE / "noncry_wav"
OUT_CSV = BASE / "features.csv"

def extract_features(wav_path: Path) -> dict:
    y, sr = librosa.load(wav_path, sr=16000, mono=True)

    #ensure fixed length (3 sec)
    target_len = 5 * sr
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    # Loudness-like features (RMS)
    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))

    # Sharpness-like features (Zero Crossing Rate)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std = float(np.std(zcr))

    # Sound “fingerprint” features (MFCCs)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds = np.std(mfcc, axis=1)

    row = {
        "file": wav_path.name,
        "rms_mean": rms_mean,
        "rms_std": rms_std,
        "zcr_mean": zcr_mean,
        "zcr_std": zcr_std,
    }

    # Add MFCC columns: mfcc1_mean..mfcc13_mean, mfcc1_std..mfcc13_std
    for i in range(13):
        row[f"mfcc{i+1}_mean"] = float(mfcc_means[i])
        row[f"mfcc{i+1}_std"] = float(mfcc_stds[i])

    return row

rows = []

# Cry = 1
for f in sorted(CRY_DIR.glob("*.wav")):
    r = extract_features(f)
    r["label"] = 1
    rows.append(r)

# Non-cry = 0
for f in sorted(NON_DIR.glob("*.wav")):
    r = extract_features(f)
    r["label"] = 0
    rows.append(r)

df = pd.DataFrame(rows)

# Shuffle rows so all cry aren't grouped together
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv(OUT_CSV, index=False)
print(f"Saved: {OUT_CSV}  |  rows={len(df)}  cols={len(df.columns)}")
print(df.head(5))
