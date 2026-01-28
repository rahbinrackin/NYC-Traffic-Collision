# NYC Traffic Collision Severity Prediction

A portfolio project that builds a binary classifier to predict whether a NYC motor-vehicle collision results in a serious outcome (injury or fatality). It includes a pandas-based ML pipeline for fast iteration.

## Why This Project

- Showcases end-to-end ML workflow: data cleaning, feature engineering, model training, and evaluation.
- Focuses on imbalanced classification and responsible evaluation (F1-score).

## Key Features

- Binary target: serious outcome vs. non-serious
- Temporal feature engineering (hour of day, day of week)
- Categorical cleaning with rare-factor consolidation
- Class imbalance handling via `class_weight='balanced'`

## Tech Stack

- Python, pandas, numpy, scikit-learn
- NYC Open Data (Motor Vehicle Collisions)

## Data Source

Dataset: NYC Motor Vehicle Collisions (Crashes)
- Download from NYC Open Data and place the CSV in the project root.
- The CSV is large (~400+ MB) and should not be committed to Git.

## Project Structure

```
NYC Traffic Collision/
├── NYC Traffic Collision Severity Prediction.py  # ML pipeline (pandas)
├── requirements.txt
├── Motor_Vehicle_Collisions_Crashes.csv          # Not committed
└── README.md
```

## Quick Start (Pandas Pipeline)

```bash
cd "NYC Traffic Collision"
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python "NYC Traffic Collision Severity Prediction.py"
```

What you get:
- Preprocessing + feature engineering
- RandomForest training with class balancing
- Classification report (including F1 for serious outcomes)

## Notes on Reproducibility

- The CSV is external and excluded from Git.
- Model results are printed at runtime (no hardcoded metrics).
- Random seed is fixed (`random_state=42`) for consistent runs.