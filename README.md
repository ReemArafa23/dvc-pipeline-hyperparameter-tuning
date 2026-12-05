# DVC + MLflow Pipeline with Hyperparameter Tuning

A reproducible machine learning pipeline that uses **DVC** to version data and pipeline stages and **MLflow** to track experiments. The model predicts the `quality` label of the dataset.

## Pipeline stages (`dvc.yaml`)

| Stage | Script | What it does |
|-------|--------|--------------|
| preprocess | `preprocess.py` | Splits the data into `data/train.csv` and `data/test.csv` |
| train | `train.py` | Trains a baseline Random Forest classifier, saves `model.joblib` and logs the run to MLflow |
| tune | `tune.py` | Tunes an RBF-kernel SVM over different `C` values as nested MLflow runs and logs test accuracy for each |

## How to run

```bash
pip install dvc mlflow scikit-learn pandas
dvc repro      # runs preprocess -> train -> tune
mlflow ui      # compare the runs at http://localhost:5000
```

## Tech stack

Python · scikit-learn · DVC · MLflow
