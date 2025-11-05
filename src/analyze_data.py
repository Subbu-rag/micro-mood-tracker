#!/usr/bin/env python3
"""
analyze_data.py

- Loads data/mood_log.csv
- Produces:
  - correlation heatmap for numeric features
  - boxplots of noise_db and light_intensity by mood
- Prints simple anomaly detection for noise_db using z-score (abs(z) > 3)
- Saves plots to outputs/plots/
- Robust to missing file or missing values.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore

# Directories and paths
ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "data", "mood_log.csv")
OUTPUT_DIR = os.path.join(ROOT, "outputs", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    if not os.path.exists(DATA_PATH):
        print("No data found at", DATA_PATH)
        print("Run src/collect_data.py to create data.")
        return None

    df = pd.read_csv(DATA_PATH)

    # ✅ Drop garbage columns like "Unnamed: 1"
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # ✅ Enforce correct columns only
    expected = ["timestamp", "noise_db", "light_intensity", "mood"]
    df = df[[c for c in df.columns if c in expected]]

    # ✅ Convert numeric safely
    df["noise_db"] = pd.to_numeric(df.get("noise_db", pd.Series()), errors="coerce")
    df["light_intensity"] = pd.to_numeric(df.get("light_intensity", pd.Series()), errors="coerce")

    # ✅ Drop rows missing mood (bad data)
    df = df.dropna(subset=["mood"])

    return df



def correlation_heatmap(df):
    numeric = df[['noise_db', 'light_intensity']].copy()
    corr = numeric.corr()
    plt.figure(figsize=(4, 3))
    sns.heatmap(corr, annot=True, vmin=-1, vmax=1, cmap='vlag', square=True, cbar=False)
    plt.title("Feature correlation")
    out_file = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print("Saved correlation heatmap to", out_file)


def boxplots_by_mood(df):
    valid_df = df.dropna(subset=['noise_db', 'light_intensity'])
    if valid_df.empty:
        print("Not enough valid numeric data for boxplots.")
        return

    for col in ['noise_db', 'light_intensity']:
        moods = sorted(valid_df['mood'].dropna().unique())
        if len(moods) < 1:
            print(f"No valid moods for {col} boxplot.")
            continue

        plt.figure(figsize=(6, 4))
        sns.boxplot(x='mood', y=col, data=valid_df, order=moods)
        plt.title(f"{col} by mood")
        plt.xlabel("Mood")
        plt.ylabel(col)
        out_file = os.path.join(OUTPUT_DIR, f"boxplot_{col}_by_mood.png")
        plt.tight_layout()
        plt.savefig(out_file, dpi=150)
        plt.close()
        print("Saved boxplot to", out_file)


def noise_anomalies(df, z_threshold=3.0):
    # Use z-score, ignoring NaNs
    if 'noise_db' not in df.columns:
        print("No noise_db column.")
        return
    noise = df['noise_db'].dropna()
    if noise.empty:
        print("No numeric noise_db values to analyze.")
        return
    zs = zscore(noise)
    # zscore returns array aligned with noise (without NaN) — map back
    noise_index = noise.index
    anomaly_mask = np.abs(zs) > z_threshold
    anomalies = df.loc[noise_index[anomaly_mask], ['timestamp', 'noise_db', 'mood']]
    if anomalies.empty:
        print("No noise anomalies found (z > {:.1f}).".format(z_threshold))
    else:
        print(f"Noise anomalies (|z| > {z_threshold}):")
        print(anomalies.to_string(index=False))


def main():
    print("=== Micro-Mood Tracker: Analyze Data ===")
    df = load_data()
    if df is None:
        return
    # Show a small summary
    print("Loaded", len(df), "rows.")
    print(df.head(5).to_string(index=False))
    # Correlation heatmap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        correlation_heatmap(df)
        boxplots_by_mood(df)
    # Anomaly detection
    noise_anomalies(df, z_threshold=3.0)
    print("Analysis complete. Plots saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
