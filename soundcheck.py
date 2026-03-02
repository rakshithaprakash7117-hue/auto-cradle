import sounddevice as sd
import numpy as np

SR = 16000          # sample rate
CH = 1              # mono
BLOCK = 1600        # 0.1 sec chunks (16000 * 0.1)

def callback(indata, frames, time, status):
    if status:
        print("Status:", status)
    x = indata[:, 0]                 # mono channel
    rms = np.sqrt(np.mean(x**2))     # loudness measure
    print(f"RMS: {rms:.4f}")

with sd.InputStream(samplerate=SR, channels=CH, blocksize=BLOCK, callback=callback):
    print("Listening... speak into the mic. Ctrl+C to stop.")
    while True:
        sd.sleep(1000)
