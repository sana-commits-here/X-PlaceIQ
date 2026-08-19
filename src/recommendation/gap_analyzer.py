from typing import Dict, Any, List


class PlacementGapAnalyzer:
    """
    Analyzes negative feature contributions and raw student inputs to identify
    academic, technical, and soft-skill deficiencies.
    """

    BENCHMARKS = {
        "cgpa": 7.5,
        "internships": 1,
        "projects": 2,
        "workshops_certifications": 2,
        "aptitude_test_score": 70.0,
        "soft_skills_rating": 3.5,
        "hackathons_participated": 1,
        "coding_test_score": 65.0
    }

    ACTION_MAP = {
        "coding_test_score": {
            "category": "Coding & Problem Solving",
            "message": "Data Structures, Algorithms & LeetCode medium-level problem practice required."
        },
        "aptitude_test_score": {
            "category": "Quantitative & Logical Aptitude",
            "message": "Aptitude training on speed math, data interpretation, and logical puzzles needed."
        },
        "soft_skills_rating": {
            "category": "Communication & Interpersonal",
            "message": "Focus on mock HR interviews, active listening, and technical articulation."
        },
        "internships": {
            "category": "Industry Experience",
            "message": "Secure a 2-3 month industry internship or open-source contribution fellowship."
        },
        "projects": {
            "category": "Hands-on Engineering",
            "message": "Build end-to-end full-stack or AI/ML deployed capstone projects."
        },
        "workshops_certifications": {
            "category": "Certifications & Upskilling",
            "message": "Earn recognized cloud/domain credentials (AWS, Azure, DeepLearning.AI)."
        },
        "hackathons_participated": {
            "category": "Competitive Problem Solving",
            "message": "Participate in hackathons (Smart India Hackathon, Devpost, Kaggle Competitions)."
        },
        "cgpa": {
            "category": "Academic Consistency",
            "message": "Improve core semester subject grades to clear baseline corporate cutoffs."
        }
    }

    @classmethod
    def identify_gaps(
        cls,
        raw_inputs: Dict[str, Any],
        shap_contributions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Synthesizes raw performance against target benchmarks and SHAP negative attributions.
        """
        identified_gaps = []

        # 1. Inspect negative SHAP contributors
        shap_negatives = {
            item["feature"]: item["shap_value"]
            for item in shap_contributions
            if item.get("impact") == "negative"
        }

        # 2. Match against feature benchmarks and compute severity
        for feature, benchmark in cls.BENCHMARKS.items():
            current_val = float(raw_inputs.get(feature, 0))
            is_below_benchmark = current_val < benchmark
            has_negative_shap = feature in shap_negatives

            if is_below_benchmark or has_negative_shap:
                deficit = round(benchmark - current_val, 2)
                shap_penalty = abs(shap_negatives.get(feature, 0.0))

                # Categorize gap severity
                if shap_penalty > 0.05 or deficit > (0.4 * benchmark):
                    severity = "Critical"
                else:
                    severity = "Moderate"

                action_info = cls.ACTION_MAP.get(
                    feature,
                    {"category": "General Improvement", "message": f"Improve {feature}."}
                )

                identified_gaps.append({
                    "feature": feature,
                    "category": action_info["category"],
                    "current_value": current_val,
                    "target_benchmark": benchmark,
                    "deficit": max(0.0, deficit),
                    "shap_impact": shap_negatives.get(feature, 0.0),
                    "severity": severity,
                    "action_item": action_info["message"]
                })

        # Sort with Critical severity first
        return sorted(identified_gaps, key=lambda x: (x["severity"] == "Critical", x["deficit"]), reverse=True)


if __name__ == "__main__":
    sample_raw = {
        "cgpa": 6.8,
        "internships": 0,
        "projects": 1,
        "workshops_certifications": 1,
        "aptitude_test_score": 58.0,
        "soft_skills_rating": 2.5,
        "hackathons_participated": 0,
        "coding_test_score": 45.0,
        "primary_stream": "CSE"
    }
    sample_shap = [
        {"feature": "coding_test_score", "shap_value": -0.08, "impact": "negative"},
        {"feature": "internships", "shap_value": -0.06, "impact": "negative"},
        {"feature": "cgpa", "shap_value": 0.02, "impact": "positive"}
    ]
    gaps = PlacementGapAnalyzer.identify_gaps(sample_raw, sample_shap)
    print(f"[SUCCESS] Gaps Identified: {len(gaps)}")
    for g in gaps:
        print(f" - [{g['severity']}] {g['category']}: Current={g['current_value']} (Target: {g['target_benchmark']})")