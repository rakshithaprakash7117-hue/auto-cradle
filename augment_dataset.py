import librosa
import soundfile as sf
import numpy as np
from pathlib import Path

SR = 16000

# Map: input_folder → output_folder
FOLDERS = {
    "dataset/cry_wav":    "dataset/cry_aug",
    "dataset/noncry_wav": "dataset/noncry_aug",
}


def augment(y: np.ndarray, sr: int):
    """Yield (suffix, augmented_audio) pairs."""
    yield "orig", y

    # Time stretch
    yield "ts_fast", librosa.effects.time_stretch(y, rate=1.15)
    yield "ts_slow", librosa.effects.time_stretch(y, rate=0.85)

    # Pitch shift
    yield "ps_up",   librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
    yield "ps_down", librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)

    # Add noise
    noise = np.random.randn(len(y)).astype(np.float32) * 0.005
    yield "noise", (y + noise).clip(-1, 1)

    # Volume scaling
    scale = np.random.uniform(0.6, 1.4)
    yield "vol", (y * scale).clip(-1, 1)


def process_folder(src: str, dst: str):
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)

    wav_files = list(src_path.glob("*.wav"))
    print(f"\n{src} → {dst}  ({len(wav_files)} original files)")

    for wav in wav_files:
        y, sr = librosa.load(wav, sr=SR, mono=True)
        for suffix, y_aug in augment(y, SR):
            out_name = f"{wav.stem}__{suffix}.wav"
            out_path = dst_path / out_name
            sf.write(out_path, y_aug, SR)

    augmented = list(dst_path.glob("*.wav"))
    print(f"  → {len(augmented)} files in {dst}")


if __name__ == "__main__":
    for src, dst in FOLDERS.items():
        process_folder(src, dst)

    print("\n✅ Done! Now:")
    print("  1. Update make_csv.py to point at cry_aug/ and noncry_aug/")
    print("  2. Re-run make_csv.py to regenerate features.csv")
    print("  3. Re-run svm_cv.py to retrain the model")
