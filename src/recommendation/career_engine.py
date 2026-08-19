from typing import Dict, Any, List


class CareerRecommendationEngine:
    """
    Generates domain-specific career pathways, certifications, and a structured
    learning roadmap based on individual gap analyses.
    """

    CAREER_TAXONOMY = {
        "CSE": [
            {
                "role": "Software Development Engineer (SDE / Backend)",
                "prerequisites": ["Data Structures & Algorithms", "System Design", "Java / Python / Go", "RDBMS & NoSQL"],
                "certifications": ["AWS Certified Developer Associate", "Oracle Certified Professional: Java SE"],
                "recommended_project": "Distributed Task Queue with Redis and FastAPI or Spring Boot"
            },
            {
                "role": "AI / Machine Learning Engineer",
                "prerequisites": ["Python", "PyTorch / TensorFlow", "Scikit-Learn", "Model Deployment (Docker/FastAPI)"],
                "certifications": ["DeepLearning.AI TensorFlow Developer", "AWS Machine Learning Specialty"],
                "recommended_project": "End-to-End Multimodal Vision or NLP Pipeline with Streamlit & Docker"
            }
        ],
        "IT": [
            {
                "role": "Full Stack Web Developer",
                "prerequisites": ["React / Next.js", "Node.js / Django", "PostgreSQL", "REST & GraphQL APIs"],
                "certifications": ["Meta Front-End Developer Professional Certificate", "MongoDB Certified Developer"],
                "recommended_project": "Real-time Collaborative SaaS Workspace with WebSockets"
            },
            {
                "role": "DevOps & Cloud Engineer",
                "prerequisites": ["Linux Administration", "Docker & Kubernetes", "CI/CD Pipelines", "Terraform"],
                "certifications": ["AWS Certified Solutions Architect", "Certified Kubernetes Administrator (CKA)"],
                "recommended_project": "Automated Multi-Environment GitOps CI/CD Deployment with Kubernetes"
            }
        ],
        "ECE": [
            {
                "role": "Embedded Systems & IoT Engineer",
                "prerequisites": ["Embedded C / C++", "Microcontrollers (STM32/ESP32)", "RTOS", "UART/SPI/I2C Protocols"],
                "certifications": ["Arm Accredited Engineer", "Coursera: Developing Industrial IoT Solutions"],
                "recommended_project": "Edge AI Surveillance & Telemetry Node with FreeRTOS & MQTT"
            },
            {
                "role": "VLSI Design & Verification Engineer",
                "prerequisites": ["Verilog / SystemVerilog", "Digital Design", "UVM Methodology", "Static Timing Analysis"],
                "certifications": ["Cadence VLSI Certification", "Synopsys Design Verification Specialist"],
                "recommended_project": "Configurable RISC-V 5-Stage Pipelined Processor Core in Verilog"
            }
        ]
    }

    # Fallback for streams like Civil, Mechanical, EE
    DEFAULT_TAXONOMY = [
        {
            "role": "Data Analyst & Business Intelligence Specialist",
            "prerequisites": ["SQL", "Power BI / Tableau", "Python (Pandas/NumPy)", "Applied Statistics"],
            "certifications": ["Google Data Analytics Professional Certificate", "Microsoft Certified: Power BI Data Analyst"],
            "recommended_project": "Interactive Industry KPI Dashboard with Automated ETL Pipelines"
        },
        {
            "role": "Technical Systems Engineer / Consultant",
            "prerequisites": ["Core Domain Knowledge", "Python Automation", "Agile Methodologies", "Business Communication"],
            "certifications": ["CAPM (Certified Associate in Project Management)", "ITIL Foundation"],
            "recommended_project": "Domain Process Optimization Model using Operations Research & Python"
        }
    ]

    @classmethod
    def generate_recommendations(
        cls,
        raw_inputs: Dict[str, Any],
        gaps: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Synthesizes student attributes and gaps into a unified career guidance profile.
        """
        stream = raw_inputs.get("primary_stream", "CSE").upper()
        career_paths = cls.CAREER_TAXONOMY.get(stream, cls.DEFAULT_TAXONOMY)

        # Extract primary focus areas from identified critical gaps
        priority_actions = [g["action_item"] for g in gaps if g["severity"] == "Critical"]
        if not priority_actions:
            priority_actions = [g["action_item"] for g in gaps]

        # Construct dynamic 90-day structured roadmap
        roadmap = [
            {
                "stage": "Month 1 (Foundations & Core Technical Drills)",
                "focus": "Algorithm Mastery & Core Gaps",
                "milestones": [
                    "Complete 50 LeetCode / HackerRank problems covering Arrays, Strings, HashMaps, and Binary Search.",
                    "Review quantitative aptitude shortcuts (Speed Math, Permutations, Probability, Syllogisms).",
                    "Conduct weekly recorded 15-minute self-pitch and behavioral question drills."
                ]
            },
            {
                "stage": "Month 2 (Engineering & Project Execution)",
                "focus": "Applied Project & Certification",
                "milestones": [
                    f"Implement recommended capstone project: {career_paths[0]['recommended_project']}.",
                    f"Enroll and complete certification: {career_paths[0]['certifications'][0]}.",
                    "Publish clean project codebase with architecture diagrams to GitHub."
                ]
            },
            {
                "stage": "Month 3 (Mock Interviews & Industry Outreach)",
                "focus": "Placement Readiness & Full-Length Simulations",
                "milestones": [
                    "Take 5 timed, full-length company aptitude and coding assessment simulations.",
                    "Conduct 3 peer-to-peer technical mock interviews focusing on system design and edge cases.",
                    "Finalize ATS-optimized one-page resume highlighting quantified impact metrics."
                ]
            }
        ]

        return {
            "recommended_careers": career_paths,
            "priority_action_items": priority_actions[:4],
            "learning_roadmap": roadmap
        }


if __name__ == "__main__":
    from src.recommendation.gap_analyzer import PlacementGapAnalyzer

    sample_raw = {
        "cgpa": 7.1,
        "internships": 0,
        "projects": 1,
        "workshops_certifications": 1,
        "aptitude_test_score": 62.0,
        "soft_skills_rating": 3.0,
        "hackathons_participated": 0,
        "coding_test_score": 52.0,
        "primary_stream": "CSE"
    }
    sample_shap = [{"feature": "coding_test_score", "shap_value": -0.09, "impact": "negative"}]

    gaps = PlacementGapAnalyzer.identify_gaps(sample_raw, sample_shap)
    recs = CareerRecommendationEngine.generate_recommendations(sample_raw, gaps)

    print("\n[SUCCESS] Recommended Career Profiles:")
    for role in recs["recommended_careers"]:
        print(f" - Role: {role['role']}")
        print(f"   Project: {role['recommended_project']}")