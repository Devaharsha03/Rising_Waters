"""
Rising Waters: A Machine Learning Approach to Flood Prediction
Step 7: Flask Web Application

Pages:
  /                -> Home page
  /predict         -> Prediction input form
  /result          -> Flood chance / no-flood chance result (POST)
"""
import os
import joblib
import numpy as np
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "floods.save")

app = Flask(__name__)


bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
scaler = bundle["scaler"]
feature_names = bundle["feature_names"]
model_name = bundle["model_name"]
model_accuracy = bundle["accuracy"]

FIELD_META = {
    "Temp":        {"label": "Temperature (°C)",              "placeholder": "e.g. 29"},
    "Humidity":    {"label": "Humidity (%)",                  "placeholder": "e.g. 74"},
    "Cloud Cover": {"label": "Cloud Cover (%)",                "placeholder": "e.g. 36"},
    "ANNUAL":      {"label": "Annual Rainfall (mm)",           "placeholder": "e.g. 3100"},
    "Jan-Feb":     {"label": "Jan-Feb Rainfall (mm)",          "placeholder": "e.g. 20"},
    "Mar-May":     {"label": "Mar-May Rainfall (mm)",          "placeholder": "e.g. 350"},
    "Jun-Sep":     {"label": "Jun-Sep (Monsoon) Rainfall (mm)","placeholder": "e.g. 2200"},
    "Oct-Dec":     {"label": "Oct-Dec Rainfall (mm)",          "placeholder": "e.g. 550"},
    "avgjune":     {"label": "Average June Rainfall (mm)",    "placeholder": "e.g. 220"},
    "sub":         {"label": "Sub-region Rainfall Index (mm)","placeholder": "e.g. 440"},
}


@app.route("/")
def home():
    return render_template("home.html", model_name=model_name,
                            model_accuracy=round(model_accuracy * 100, 2))


@app.route("/predict", methods=["GET"])
def predict_form():
    fields = [{"name": f, **FIELD_META[f]} for f in feature_names]
    return render_template("predict.html", fields=fields)


@app.route("/result", methods=["POST"])
def result():
    try:
        values = [float(request.form[f]) for f in feature_names]
    except (KeyError, ValueError):
        fields = [{"name": f, **FIELD_META[f]} for f in feature_names]
        return render_template(
            "predict.html", fields=fields,
            error="Please enter valid numeric values for every field."
        )

    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]

   
    try:
        proba = model.predict_proba(X_scaled)[0][1]
    except AttributeError:
        proba = None

    inputs = dict(zip(feature_names, values))

    if prediction == 1:
        return render_template("flood_result.html", inputs=inputs, proba=proba,
                                fields=[{"name": f, **FIELD_META[f]} for f in feature_names])
    else:
        return render_template("no_flood_result.html", inputs=inputs, proba=proba,
                                fields=[{"name": f, **FIELD_META[f]} for f in feature_names])


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
