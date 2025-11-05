#!/usr/bin/env python3
"""
predict.py

Captures noise + light just like collect_data.py,
loads the trained model, and predicts your mood
WITHOUT asking for manual input.
"""

import os
import time
import numpy as np
import math
from datetime import datetime
import joblib

# Try imports for sensors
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


ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "model.joblib")


def record_audio(duration=1.0, fs=44100):
    if not SOUNDDEVICE_AVAILABLE:
        print("Microphone not available.")
        return None
    try:
        print("Recording audio...")
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()  # Just wait
        return np.squeeze(recording)
    except Exception as e:
        print("Audio capture failed:", e)
        return None


def audio_to_db(samples, reference=1.0):
    if samples is None or len(samples) == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms <= 0:
        return -float("inf")
    return 20.0 * math.log10(rms / reference)


def sample_camera_light():
    if not CV2_AVAILABLE:
        print("Webcam not available.")
        return None
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open webcam.")
            return None

        # warmup
        for _ in range(3):
            ret, frame = cap.read()
            if not ret:
                break
            time.sleep(0.05)

        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("Failed to capture frame.")
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))
    except Exception as e:
        print("Camera error:", e)
        return None


def main():
    print("=== Mood Prediction (Automatic) ===")

    # Load model
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Train first using: python train_model.py")
        return

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    le = bundle["label_encoder"]

    # Capture sensors
    audio = record_audio()
    noise_db = audio_to_db(audio)
    print("Noise (dB):", noise_db)

    light = sample_camera_light()
    print("Light intensity:", light)

    if noise_db is None or light is None:
        print("Not enough sensor data to predict.")
        return

    X = np.array([[noise_db, light]])
    pred_encoded = model.predict(X)[0]
    pred_label = le.inverse_transform([pred_encoded])[0]

    print("\n=========================")
    print(" Predicted Mood:", pred_label.upper())
    print("=========================")


if __name__ == "__main__":
    main()
