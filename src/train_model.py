#!/usr/bin/env python3
"""
train_model.py

- Loads data/mood_log.csv
- Trains a RandomForestClassifier to predict mood from noise_db and light_intensity
- Prints classification metrics (classification report & confusion matrix)
- Saves trained model and label encoder to models/model.joblib

Notes:
- Rows with missing numeric features are dropped.
- Requires at least 2 classes in the dataset to train.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "data", "mood_log.csv")
MODELS_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.joblib")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_and_prepare():
    if not os.path.exists(DATA_PATH):
        print("No data found at", DATA_PATH)
        print("Collect data first with src/collect_data.py")
        return None, None, None
    df = pd.read_csv(DATA_PATH)
    df['noise_db'] = pd.to_numeric(df.get('noise_db', pd.Series()), errors='coerce')
    df['light_intensity'] = pd.to_numeric(df.get('light_intensity', pd.Series()), errors='coerce')
    df = df[['noise_db', 'light_intensity', 'mood']].copy()
    # Drop rows where both features are missing or mood missing
    df = df.dropna(subset=['mood'])
    # For features, drop rows with NaN (or you could impute; here we drop)
    df_feat = df.dropna(subset=['noise_db', 'light_intensity'])
    if df_feat.empty:
        print("No rows with both noise_db and light_intensity present. Need more data.")
        return None, None, None
    X = df_feat[['noise_db', 'light_intensity']].values
    y = df_feat['mood'].values
    return X, y, df_feat


def train_and_evaluate(X, y):
    # Check there are at least 2 classes
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print("Need at least two different mood labels to train. Found:", unique_classes)
        return None, None

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # If small dataset, use stratified split; else still do a split
    test_size = 0.2 if len(y_enc) >= 10 else 0.3
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=42, stratify=y_enc
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save model and label encoder together
    joblib.dump({"model": clf, "label_encoder": le}, MODEL_PATH)
    print("Saved model to", MODEL_PATH)
    return clf, le


def main():
    print("=== Micro-Mood Tracker: Train Model ===")
    X, y, df = load_and_prepare()
    if X is None:
        return
    clf, le = train_and_evaluate(X, y)
    if clf is None:
        print("Training did not run due to insufficient classes or data.")
    else:
        print("Training complete.")


if __name__ == "__main__":
    main()
