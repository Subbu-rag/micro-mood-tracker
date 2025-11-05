


# File: `src/collect_data.py`
#!/usr/bin/env python3
"""
collect_data.py

- Records a short audio sample (if microphone available) and computes noise level (dB).
- Captures a single webcam frame (if camera available) and computes mean brightness.
- Prompts user to enter mood (happy / neutral / stressed).
- Appends a row to data/mood_log.csv with columns:
  timestamp,noise_db,light_intensity,mood

Robust to missing sensors: sets noise_db or light_intensity to NaN and continues.
"""

import os
import sys
import time
from datetime import datetime
import csv
import math

import numpy as np
import pandas as pd

# Try importing optional libs and mark availability
try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    SOUNDDEVICE_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CSV_PATH = os.path.join(DATA_DIR, "mood_log.csv")


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)


def record_audio(duration=1.0, fs=44100):
    if not SOUNDDEVICE_AVAILABLE:
        print("sounddevice not available — skipping audio recording.")
        return None

    try:
        print(f"Recording audio for {duration} seconds...")
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()  # ✅ compatible version
        recording = np.squeeze(recording)
        return recording
    except Exception as e:
        print("Audio capture failed:", e)
        return None



def audio_to_db(samples, reference=1.0):
    """
    Convert audio samples (float32 -1..1) to an approximate decibel RMS number.
    Returns None if samples is None or empty.
    """
    if samples is None or len(samples) == 0:
        return None
    # Compute RMS
    rms = float(np.sqrt(np.mean(np.square(samples))))
    # Avoid log of zero
    if rms <= 0:
        return -float('inf')
    # dBFS approximation relative to reference
    db = 20.0 * math.log10(rms / reference)
    return db


def sample_camera_light():
    """
    Capture one frame from default camera and compute mean brightness (0-255).
    Returns None if camera unavailable.
    """
    if not CV2_AVAILABLE:
        print("OpenCV (cv2) not available — skipping camera sampling.")
        return None

    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open webcam — skipping camera sampling.")
            return None

        # Warm up camera a little
        for _ in range(3):
            ret, frame = cap.read()
            if not ret:
                break
            time.sleep(0.05)

        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("Failed to read frame from webcam.")
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))  # 0-255
        return mean_brightness
    except Exception as e:
        print("Camera sampling failed:", e)
        return None


def ask_mood():
    valid = {"happy", "neutral", "stressed"}
    while True:
        mood = input("Enter mood (happy / neutral / stressed): ").strip().lower()
        if mood in valid:
            return mood
        else:
            print("Invalid mood. Please type one of: happy, neutral, stressed")


def append_row(timestamp, noise_db, light_intensity, mood):
    header = ["timestamp", "noise_db", "light_intensity", "mood"]
    file_exists = os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        # Use empty string for None to make CSV easier to read
        row = [
            timestamp,
            "" if noise_db is None else ("{:.3f}".format(noise_db)),
            "" if light_intensity is None else ("{:.3f}".format(light_intensity)),
            mood
        ]
        writer.writerow(row)
    print(f"Appended data to {CSV_PATH}")


def main():
    ensure_dirs()
    print("=== Micro-Mood Tracker: Collect Data ===")
    print("This will try to read microphone and webcam (if available). You can still enter mood if sensors missing.")
    # Record audio
    samples = record_audio(duration=1.0)
    noise_db = audio_to_db(samples, reference=1.0) if samples is not None else None
    if noise_db is None:
        print("Noise dB: N/A")
    else:
        print(f"Noise (approx dB): {noise_db:.2f}")

    # Sample camera
    light = sample_camera_light()
    if light is None:
        print("Light intensity: N/A")
    else:
        print(f"Light intensity (mean grayscale 0-255): {light:.2f}")

    mood = ask_mood()
    from datetime import datetime, timezone
    timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')

    append_row(timestamp, noise_db, light, mood)
    print("Done.")


if __name__ == "__main__":
    main()
