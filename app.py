from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load artifacts
scaler = joblib.load("scaler.pkl")
model = joblib.load("xgboost_model.pkl")
encoder = joblib.load("label_encoder.pkl")   # LabelEncoder for risk_level

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            bp = request.form["blood_pressure"]
            if "/" not in bp:
                raise ValueError("Use format 120/80 for blood pressure")

            systolic, diastolic = map(int, bp.split("/"))
            if systolic <= 50 or diastolic <= 30:
                raise ValueError("Invalid blood pressure values")

            features = [
                float(request.form["age"]),
                float(request.form["bmi"]),
                float(request.form["gestational_age"]),
                int(request.form.get("previous_c_section", 0)),
                int(request.form.get("previous_miscarriages", 0)),
                int(request.form.get("previous_preterm_birth", 0)),
                int(request.form.get("chronic_hypertension", 0)),
                int(request.form.get("diabetes", 0)),
                int(request.form.get("gestational_diabetes", 0)),
                int(request.form.get("preeclampsia_history", 0)),
                float(request.form["hb_level"]),
                float(request.form["urine_protein"]),
                float(request.form["blood_glucose"]),
                systolic,
                diastolic,
            ]

            scaled_features = scaler.transform([features])
            pred_class = model.predict(scaled_features)[0]
            risk_level = encoder.inverse_transform([pred_class])[0]
            confidence = round(np.max(model.predict_proba(scaled_features)) * 100, 2)

            return render_template("index.html",
                                   prediction=risk_level,
                                   probability=confidence)

        except Exception as e:
            return render_template("index.html", error=f"Error: {str(e)}")

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)