from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for

from train_model import FEATURE_COLUMNS, MODEL_PATH, train_model


app = Flask(__name__)
app.config["SECRET_KEY"] = "exam-score-demo-secret-key"

LOGIN_USERNAME = "admin"
LOGIN_PASSWORD = "admin123"


FIELD_LIMITS = {
    "study_hours": (0, 12),
    "previous_score": (0, 100),
    "attendance": (0, 100),
    "sleep_hours": (0, 12),
    "internet_quality": (1, 10),
    "assignments_completed": (0, 100),
    "mock_test_score": (0, 100),
    "stress_level": (1, 10),
}

DEFAULT_VALUES = {
    "study_hours": 5,
    "previous_score": 75,
    "attendance": 82,
    "sleep_hours": 7,
    "internet_quality": 8,
    "assignments_completed": 80,
    "mock_test_score": 76,
    "stress_level": 4,
}


def load_model():
    if not Path(MODEL_PATH).exists():
        train_model()
    return joblib.load(MODEL_PATH)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def parse_form(form_data):
    values = {}

    for field in FEATURE_COLUMNS:
        raw_value = form_data.get(field, "").strip()
        if raw_value == "":
            raise ValueError("Please fill in all fields.")

        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError("All fields must be valid numbers.") from exc

        minimum, maximum = FIELD_LIMITS[field]
        if value < minimum or value > maximum:
            label = field.replace("_", " ").title()
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")

        values[field] = value

    return values


def parse_day_count(form_data) -> int:
    raw_value = form_data.get("day_count", "7").strip()
    if raw_value == "":
        raise ValueError("Please enter how many days to predict.")

    try:
        day_count = int(raw_value)
    except ValueError as exc:
        raise ValueError("Days must be a whole number.") from exc

    if day_count < 1 or day_count > 30:
        raise ValueError("Days must be between 1 and 30.")

    return day_count


def projected_values_for_day(values, day_number: int):
    projected = values.copy()
    days_passed = day_number - 1

    projected["study_hours"] = clamp(values["study_hours"] + days_passed * 0.25, 0, 12)
    projected["attendance"] = clamp(values["attendance"] + days_passed * 0.45, 0, 100)
    projected["sleep_hours"] = clamp(values["sleep_hours"] + days_passed * 0.05, 0, 12)
    projected["internet_quality"] = clamp(values["internet_quality"] + days_passed * 0.03, 1, 10)
    projected["assignments_completed"] = clamp(
        values["assignments_completed"] + days_passed * 1.25,
        0,
        100,
    )
    projected["mock_test_score"] = clamp(values["mock_test_score"] + days_passed * 0.8, 0, 100)
    projected["stress_level"] = clamp(values["stress_level"] - days_passed * 0.08, 1, 10)

    return projected


def grade_for_score(score: float) -> str:
    if score >= 90:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "Needs Improvement"


def advice_for(values, score: float) -> list[str]:
    advice = []

    if values["study_hours"] < 4:
        advice.append("Increase daily study time and keep a fixed revision schedule.")
    if values["mock_test_score"] < 65:
        advice.append("Practice more mock tests and review incorrect answers.")
    if values["attendance"] < 75:
        advice.append("Improve attendance to avoid missing important online sessions.")
    if values["assignments_completed"] < 70:
        advice.append("Complete more assignments because they reinforce exam topics.")
    if values["sleep_hours"] < 6:
        advice.append("Improve sleep so memory and concentration stay strong.")
    if values["internet_quality"] < 6:
        advice.append("Use a more stable internet connection before online exams.")
    if values["stress_level"] > 7:
        advice.append("Use short breaks and lighter revision blocks to reduce stress.")

    if not advice:
        if score >= 85:
            advice.append("Great preparation pattern. Keep the same routine and revise weak topics.")
        else:
            advice.append("Your habits are balanced. Focus on topic-wise revision to lift the score further.")

    return advice[:3]


def predict_score(model, values) -> float:
    input_frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    return clamp(float(model.predict(input_frame)[0]), 0, 100)


def build_daily_predictions(model, values, day_count: int):
    predictions = []

    for day_number in range(1, day_count + 1):
        projected = projected_values_for_day(values, day_number)
        predicted_score = predict_score(model, projected)
        predictions.append(
            {
                "day": day_number,
                "score": round(predicted_score, 2),
                "grade": grade_for_score(predicted_score),
                "study_hours": round(projected["study_hours"], 1),
                "attendance": round(projected["attendance"], 1),
                "assignments_completed": round(projected["assignments_completed"], 1),
                "mock_test_score": round(projected["mock_test_score"], 1),
                "stress_level": round(projected["stress_level"], 1),
            }
        )

    return predictions


def save_prediction_history(values, result, day_count: int) -> None:
    history = session.get("prediction_history", [])
    history.insert(
        0,
        {
            "score": result["score"],
            "grade": result["grade"],
            "day_count": day_count,
            "study_hours": values["study_hours"],
            "attendance": values["attendance"],
            "mock_test_score": values["mock_test_score"],
            "stress_level": values["stress_level"],
        },
    )
    session["prediction_history"] = history[:8]


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("logged_in"):
        return redirect(url_for("index"))

    error = None

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username == LOGIN_USERNAME and password == LOGIN_PASSWORD:
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("index"))

        error = "Invalid username or password."

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/clear-history", methods=["POST"])
def clear_history():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    session.pop("prediction_history", None)
    return redirect(url_for("history"))


@app.route("/")
def index():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    return render_template(
        "dashboard.html",
        username=session.get("username"),
        history=session.get("prediction_history", []),
    )


@app.route("/history")
def history():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    return render_template(
        "history.html",
        username=session.get("username"),
        history=session.get("prediction_history", []),
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    result = None
    error = None
    day_count = 7
    default_values = DEFAULT_VALUES.copy()

    if request.method == "POST":
        try:
            values = parse_form(request.form)
            day_count = parse_day_count(request.form)
            model = load_model()
            predicted_score = predict_score(model, values)
            result = {
                "score": round(predicted_score, 2),
                "grade": grade_for_score(predicted_score),
                "advice": advice_for(values, predicted_score),
                "daily_predictions": build_daily_predictions(model, values, day_count),
            }
            save_prediction_history(values, result, day_count)
            default_values = values
        except Exception as exc:
            error = str(exc)
            default_values = {
                field: request.form.get(field, default_values[field])
                for field in FEATURE_COLUMNS
            }
            day_count = request.form.get("day_count", day_count)

    return render_template(
        "predict.html",
        fields=FEATURE_COLUMNS,
        values=default_values,
        limits=FIELD_LIMITS,
        day_count=day_count,
        result=result,
        error=error,
        username=session.get("username"),
        history=session.get("prediction_history", []),
    )


if __name__ == "__main__":
    app.run(debug=True)
