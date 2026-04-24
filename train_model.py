from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "exam_scores.csv"
MODEL_PATH = ROOT / "models" / "exam_score_model.pkl"

FEATURE_COLUMNS = [
    "study_hours",
    "previous_score",
    "attendance",
    "sleep_hours",
    "internet_quality",
    "assignments_completed",
    "mock_test_score",
    "stress_level",
]
TARGET_COLUMN = "exam_score"


def train_model() -> None:
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), FEATURE_COLUMNS),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("Model trained successfully.")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Mean absolute error: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R2 score: {r2_score(y_test, predictions):.2f}")


if __name__ == "__main__":
    train_model()
