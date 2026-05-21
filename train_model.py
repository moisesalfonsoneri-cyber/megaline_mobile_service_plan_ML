from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "users_behavior.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "megaline_plan_model.joblib"
TARGET_COLUMN = "is_ultra"


def load_data() -> pd.DataFrame:
    """Carga el dataset principal del proyecto."""
    return pd.read_csv(DATA_PATH)


def train_and_save_model() -> Path:
    """Entrena el modelo aprobado y lo guarda en disco."""
    df = load_data()

    features = df.drop(columns=[TARGET_COLUMN])
    target = df[TARGET_COLUMN]

    model = RandomForestClassifier(
        random_state=54321,
        n_estimators=20,
        max_depth=7,
    )
    model.fit(features, target)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return MODEL_PATH


if __name__ == "__main__":
    saved_path = train_and_save_model()
    print(f"Modelo guardado en: {saved_path}")
