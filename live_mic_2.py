import numpy as np
import sounddevice as sd
import time
import serial

ser = serial.Serial('/dev/tty.usbserial-0001', 9600)  # change to your Mac port

SR = 22050
CHUNK_SEC = 2
HOP_SEC = 1
CRY_HOLD_SEC = 8

RMS_THRESH = 0.008
ZCR_THRESH = 0.15
ZCR_MAX    = 0.40

state = 0
cry_hold_until = 0.0
hop_samples = int(HOP_SEC * SR)
chunk_samples = int(CHUNK_SEC * SR)
ring = np.zeros(chunk_samples, dtype=np.float32)

def audio_callback(indata, frames, time_info, status):
    global ring, state, cry_hold_until

    chunk = indata[:, 0].astype(np.float32)
    ring = np.roll(ring, -len(chunk))
    ring[-len(chunk):] = chunk

    rms = float(np.sqrt(np.mean(ring**2)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(ring))) / 2))

    now = time.time()
    is_cry = rms > RMS_THRESH and ZCR_THRESH < zcr < ZCR_MAX

    if state == 0 and is_cry:
        state = 1
        cry_hold_until = now + CRY_HOLD_SEC
        print(f"🚨 CRY DETECTED | rms={rms:.4f} zcr={zcr:.3f}")
        send_until = now + 5  # send '1' for 5 seconds
        while time.time() < send_until:
            ser.write(b'1')
            time.sleep(0.2)  # send every 0.5 secs

    elif state == 1:
        if is_cry:
            cry_hold_until = now + CRY_HOLD_SEC
        if now >= cry_hold_until:
            state = 0
            print(f"✅ cry stopped")
            ser.write(b'0')                      # ← tell ESP32 cry stopped
        else:
            print(f"[CRY holding] rms={rms:.4f} zcr={zcr:.3f} left={cry_hold_until-now:.1f}s")
    else:
        print(f"[quiet] rms={rms:.4f} zcr={zcr:.3f}")

with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                    blocksize=hop_samples, callback=audio_callback):
    print("🎤 Listening...")
    try:
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:
        ser.close()
        print("Stopped.")