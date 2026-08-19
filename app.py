import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from src.config import BEST_MODEL_PATH, PREPROCESSOR_PATH, FEATURE_NAMES_PATH
from src.data.preprocessor import PlacementDataPreprocessor
from src.explainability.shap_explainer import PlacementSHAPExplainer
from src.explainability.lime_explainer import PlacementLIMEExplainer
from src.recommendation.gap_analyzer import PlacementGapAnalyzer
from src.recommendation.career_engine import CareerRecommendationEngine

app = Flask(__name__)

# Singletons initialized at startup
preprocessor = PlacementDataPreprocessor()
model = joblib.load(BEST_MODEL_PATH)
shap_explainer = PlacementSHAPExplainer()
lime_explainer = PlacementLIMEExplainer()


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict-page")
def predictor_page():
    return render_template("predictor.html")


@app.route("/analytics")
def analytics_page():
    return render_template("analytics.html")


@app.route("/about")
def about_page():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.to_dict() if request.form else request.get_json()

        student_input = {
            "cgpa": float(data.get("cgpa", 7.5)),
            "internships": int(data.get("internships", 1)),
            "projects": int(data.get("projects", 2)),
            "workshops_certifications": int(data.get("workshops_certifications", 1)),
            "aptitude_test_score": float(data.get("aptitude_test_score", 70.0)),
            "soft_skills_rating": float(data.get("soft_skills_rating", 3.5)),
            "hackathons_participated": int(data.get("hackathons_participated", 1)),
            "coding_test_score": float(data.get("coding_test_score", 65.0)),
            "primary_stream": str(data.get("primary_stream", "CSE"))
        }

        # 1. Transform raw payload
        transformed_input = preprocessor.transform_single_input(student_input)

        # 2. Inference
        prediction = int(model.predict(transformed_input)[0])
        probabilities = model.predict_proba(transformed_input)[0]
        placement_prob = float(probabilities[1])
        confidence_pct = round(placement_prob * 100, 2)

        # 3. Local Explainability (SHAP & LIME)
        shap_res = shap_explainer.explain_instance(transformed_input)
        lime_res = lime_explainer.explain_instance(transformed_input)

        # 4. Gaps and Prescriptive Guidance
        gaps = PlacementGapAnalyzer.identify_gaps(student_input, shap_res["contributions"])
        recommendations = CareerRecommendationEngine.generate_recommendations(student_input, gaps)

        return jsonify({
            "status": "success",
            "prediction": "Placed" if prediction == 1 else "Needs Upskilling / At Risk",
            "is_placed": bool(prediction == 1),
            "placement_probability": confidence_pct,
            "shap_contributions": shap_res["contributions"][:8],
            "lime_rules": lime_res["lime_rules"],
            "gaps": gaps,
            "recommendations": recommendations,
            "raw_inputs": student_input
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)