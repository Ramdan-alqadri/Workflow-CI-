"""
modelling.py - Kriteria 3 (Workflow CI)

Versi ini dijalankan lewat `mlflow run` di dalam MLflow Project, dipicu
otomatis oleh GitHub Actions setiap kali ada trigger (push ke branch main
atau workflow_dispatch manual).

Berbeda dengan modelling.py di Kriteria 2:
- TIDAK menggunakan tracking URI ke server lokal (http://127.0.0.1:5000),
  karena di lingkungan CI tidak ada MLflow server yang menyala. Sehingga
  MLflow akan otomatis mencatat run ke folder ./mlruns (file-based
  tracking) di dalam runner GitHub Actions.
- Menerima parameter data_path dari command line (dikirim oleh MLproject
  entry point), supaya path dataset bisa fleksibel.
"""

import sys
import pandas as pd
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


TARGET_COLUMN = "Survived"


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else "namadataset_preprocessing/titanic_preprocessing.csv"

    # 1. Set experiment (tracking URI dibiarkan default -> ./mlruns lokal di runner)
    mlflow.set_experiment("Eksperimen_Titanic_Muhammad-Ramdan")

    # 2. Aktifkan autolog scikit-learn
    mlflow.sklearn.autolog()

    # 3. Load & split data hasil preprocessing
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. Training model di dalam satu MLflow run
    with mlflow.start_run(run_name="RandomForest_CI"):
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
        )
        model.fit(X_train, y_train)

        test_accuracy = model.score(X_test, y_test)
        print(f"Test accuracy: {test_accuracy:.4f}")

    print("Training selesai. Artefak tersimpan di folder ./mlruns")


if __name__ == "__main__":
    main()
