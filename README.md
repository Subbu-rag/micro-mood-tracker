# Micro-Mood Tracker

Small Python project to collect simple ambient data (noise level + webcam brightness),
log manual mood labels (happy / neutral / stressed), analyze the dataset, and train a model.

## Structure

- `src/collect_data.py` — records a short audio sample, reads one webcam frame, accepts a manual mood label,
  and appends a row to `data/mood_log.csv` with columns:
  `timestamp,noise_db,light_intensity,mood`.
- `src/analyze_data.py` — loads the CSV, makes a correlation heatmap and boxplots for features by mood,
  computes noise z-scores and prints anomalies. Saves plots to `outputs/plots/`.
- `src/train_model.py` — trains a RandomForest classifier (features: noise_db, light_intensity) to predict mood,
  prints classification metrics, and saves model to `models/model.joblib`.

## Requirements

Install the requirements into a virtual environment:

```bash
python -m venv venv
source venv/bin/activate      # Linux / macOS
# venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt

If you don't have microphone or webcam available, the scripts will still run. They will set
the missing sensor values to NaN and continue (you can enter manual mood). For training/analysis,
rows with missing numeric features are dropped automatically.

Usage
1.Collect data (run as many times as you want to collect labeled samples):
 python src/collect_data.py
Follow prompts to provide a mood label (happy, neutral, stressed) or a short alias (case-insensitive).
The script records ~1 second of audio and samples one webcam frame.
2.Analyze the dataset:
 python src/analyze_data.py
This prints anomaly detection for noise and saves plots to outputs/plots/.
3.Train a model:
 python src/train_model.py
This trains a RandomForest using noise_db and light_intensity as features, prints metrics,
and writes models/model.joblib (model + label encoder inside).

Notes

The scripts create required folders (data/, models/, outputs/plots/) automatically.

collect_data.py will create data/mood_log.csv with a header if it doesn't exist.

For small datasets, the trainer checks that at least two classes exist and warns if dataset is small.

If sounddevice or OpenCV fail to initialize, the script continues and logs NaN for that feature.

Tips

Run collect_data.py multiple times in different contexts to build a richer dataset.

Use quiet vs noisy rooms and different lighting conditions to get varied samples.