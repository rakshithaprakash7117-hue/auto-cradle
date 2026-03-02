import librosa
import soundfile as sf
from pathlib import Path

BASE = Path("dataset")

folders = ["cry", "noncry"]

for folder in folders:
    src_path = BASE / folder
    dst_path = BASE / (folder + "_wav")
    dst_path.mkdir(exist_ok=True)

    for file in src_path.glob("*.m4a"):
        y, sr = librosa.load(file, sr=16000, mono=True)
        out_file = dst_path / (file.stem + ".wav")
        sf.write(out_file, y, 16000)
        print("Converted:", file.name)

print("Done.")
