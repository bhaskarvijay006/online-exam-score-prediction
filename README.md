# Online Exam Score Prediction

A Python Flask machine learning project that predicts a student's online exam score from study habits, attendance, mock test performance, assignments, sleep, internet quality, and stress level.

## Features

- Trains a regression model using `scikit-learn`
- Saves the trained model as `models/exam_score_model.pkl`
- Includes a simple login page
- Provides a Flask web form for predictions
- Shows day-by-day score forecasts
- Shows predicted score, grade, and short improvement advice
- Includes a sample dataset in `data/exam_scores.csv`

## Project Structure

```text
.
├── app.py
├── train_model.py
├── requirements.txt
├── data/
│   └── exam_scores.csv
├── models/
├── static/
│   └── style.css
└── templates/
    └── index.html
```

## Setup

Install Python 3.10 or newer, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
python app.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

Use these demo login details:

```text
Username: admin
Password: admin123
```

## Input Fields

- Study hours per day
- Previous exam score
- Attendance percentage
- Sleep hours per day
- Internet quality score from 1 to 10
- Assignments completed percentage
- Mock test score
- Stress level from 1 to 10

## Notes

This is an academic/demo project. For real institutional use, train the model on real historical student data and review fairness, privacy, and consent requirements.
