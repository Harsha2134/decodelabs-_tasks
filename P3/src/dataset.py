"""
Dataset management module for the Tech Stack Recommender.
Generates, loads, and validates the `raw_skills.csv` dataset.
"""

import os
import pandas as pd

# Constants for project directories
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
CSV_PATH = os.path.join(DATA_DIR, "raw_skills.csv")

# Standard industry dataset definition containing 25 roles and 100+ unique skills/tools
ROLE_DATA = [
    {
        "Role": "Data Scientist",
        "Category": "Data Science & AI",
        "DemandScore": 98,
        "Skills": "Python, SQL, Machine Learning, Data Analysis, Scikit-learn, TensorFlow, PyTorch, Pandas, NumPy, Git, Linux, Jupyter, R, Statistics"
    },
    {
        "Role": "Machine Learning Engineer",
        "Category": "Data Science & AI",
        "DemandScore": 99,
        "Skills": "Python, Machine Learning, TensorFlow, PyTorch, Scikit-learn, Docker, Git, Linux, MLOps, MLflow, CUDA, NumPy, Pandas, C++"
    },
    {
        "Role": "AI Engineer",
        "Category": "Data Science & AI",
        "DemandScore": 97,
        "Skills": "Python, Machine Learning, Deep Learning, PyTorch, TensorFlow, OpenAI, NLP, Computer Vision, Git, Docker, Linux, FastAPI, HuggingFace"
    },
    {
        "Role": "Backend Developer",
        "Category": "Software Engineering",
        "DemandScore": 95,
        "Skills": "Java, Python, SQL, PostgreSQL, Django, Flask, Spring Boot, Redis, Docker, Git, REST APIs, Linux, gRPC, Nginx, AWS"
    },
    {
        "Role": "Frontend Developer",
        "Category": "Software Engineering",
        "DemandScore": 93,
        "Skills": "JavaScript, TypeScript, React, HTML5, CSS3, Tailwind CSS, Next.js, Redux, Git, Webpack, Vite, Jest, NPM"
    },
    {
        "Role": "Full Stack Developer",
        "Category": "Software Engineering",
        "DemandScore": 96,
        "Skills": "JavaScript, TypeScript, React, Node.js, Express, PostgreSQL, SQL, Docker, AWS, Git, HTML5, CSS3, Tailwind CSS, REST APIs"
    },
    {
        "Role": "DevOps Engineer",
        "Category": "Cloud & DevOps",
        "DemandScore": 98,
        "Skills": "AWS, Docker, Kubernetes, Jenkins, Terraform, Ansible, Git, Linux, Bash, CI/CD, Prometheus, Grafana, Python"
    },
    {
        "Role": "Cloud Engineer",
        "Category": "Cloud & DevOps",
        "DemandScore": 94,
        "Skills": "AWS, Azure, GCP, Cloud Security, Terraform, Linux, Git, Bash, Network Administration, Docker, Python, CloudFormation"
    },
    {
        "Role": "Cybersecurity Analyst",
        "Category": "Cybersecurity",
        "DemandScore": 92,
        "Skills": "Linux, Security Auditing, Wireshark, Snort, Cryptography, Network Security, Python, Nmap, Penetration Testing, IAM, OWASP"
    },
    {
        "Role": "QA Engineer",
        "Category": "Quality Assurance",
        "DemandScore": 88,
        "Skills": "Java, Python, Selenium, PyTest, Selenium, Cypress, Playwright, Git, CI/CD, JIRA, SQL, Manual Testing, Postman"
    },
    {
        "Role": "Mobile App Developer",
        "Category": "Software Engineering",
        "DemandScore": 91,
        "Skills": "Kotlin, Swift, Dart, React Native, Flutter, Git, Android SDK, iOS SDK, Xcode, REST APIs, Firebase, Gradle"
    },
    {
        "Role": "Data Engineer",
        "Category": "Data Science & AI",
        "DemandScore": 97,
        "Skills": "Python, SQL, Spark, PySpark, Kafka, Hadoop, Airflow, PostgreSQL, Redshift, Snowflake, Docker, Git, Linux, ETL"
    },
    {
        "Role": "Database Administrator",
        "Category": "Database & Systems",
        "DemandScore": 87,
        "Skills": "SQL, Oracle, MySQL, PostgreSQL, Database Tuning, Linux, Bash, Backup Recovery, Redis, Git, Shell Scripting"
    },
    {
        "Role": "Business Analyst",
        "Category": "Business & Analytics",
        "DemandScore": 85,
        "Skills": "Excel, SQL, Tableau, PowerBI, Data Analysis, Requirements Gathering, Agile, JIRA, Scrum, Communication, User Stories"
    },
    {
        "Role": "UI/UX Developer",
        "Category": "Software Engineering",
        "DemandScore": 89,
        "Skills": "HTML5, CSS3, Sass, Tailwind CSS, JavaScript, React, Figma, Adobe XD, Prototyping, Wireframing, Git, Web Accessibility"
    },
    {
        "Role": "Site Reliability Engineer",
        "Category": "Cloud & DevOps",
        "DemandScore": 96,
        "Skills": "Python, Go, Kubernetes, Terraform, AWS, Prometheus, Grafana, Linux, Bash, Nginx, CI/CD, Docker, Git, System Administration"
    },
    {
        "Role": "MLOps Engineer",
        "Category": "Data Science & AI",
        "DemandScore": 95,
        "Skills": "Python, Machine Learning, Docker, Kubernetes, MLflow, Kubeflow, AWS, Git, Linux, Bash, CI/CD, DVC, Scikit-learn"
    },
    {
        "Role": "System Administrator",
        "Category": "Database & Systems",
        "DemandScore": 84,
        "Skills": "Linux, Bash, Windows Server, PowerShell, Active Directory, Network Administration, Virtualization, Ansible, Backup Recovery, Shell Scripting"
    },
    {
        "Role": "Software Engineer",
        "Category": "Software Engineering",
        "DemandScore": 92,
        "Skills": "C++, Java, Python, Data Structures, Algorithms, Git, Linux, SQL, Docker, Object-Oriented Design, Design Patterns"
    },
    {
        "Role": "Solutions Architect",
        "Category": "Cloud & DevOps",
        "DemandScore": 94,
        "Skills": "AWS, Azure, System Design, Microservices, Cloud Migration, Enterprise Architecture, Kubernetes, Terraform, Security, Python"
    },
    {
        "Role": "Embedded Systems Engineer",
        "Category": "Database & Systems",
        "DemandScore": 86,
        "Skills": "C, C++, Assembly, Microcontrollers, RTOS, Linux, Oscilloscope, Firmware, Git, Python, Debugging"
    },
    {
        "Role": "Information Security Engineer",
        "Category": "Cybersecurity",
        "DemandScore": 93,
        "Skills": "Cryptography, Firewall Administration, Python, Linux, Network Security, Bash, Threat Modeling, IAM, SIEM, Splunk"
    },
    {
        "Role": "Data Analyst",
        "Category": "Business & Analytics",
        "DemandScore": 90,
        "Skills": "Python, SQL, Excel, Pandas, NumPy, Tableau, PowerBI, Statistics, Data Analysis, Communication, Matplotlib"
    },
    {
        "Role": "Scrum Master",
        "Category": "Business & Analytics",
        "DemandScore": 86,
        "Skills": "Agile, Scrum, JIRA, Kanban, Facilitation, Leadership, Coaching, Communication, Risk Management"
    },
    {
        "Role": "Cloud Architect",
        "Category": "Cloud & DevOps",
        "DemandScore": 95,
        "Skills": "AWS, Cloud Design, Kubernetes, Terraform, Python, Go, System Design, Microservices, GCP, Cloud Security"
    }
]

def generate_default_dataset():
    """Generates the default synthetic dataset and saves it to csv."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created data directory: {DATA_DIR}")

    df = pd.DataFrame(ROLE_DATA)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    print(f"Generated default dataset at: {CSV_PATH}")
    return CSV_PATH

def load_dataset():
    """Loads the dataset, generating it first if missing."""
    if not os.path.exists(CSV_PATH):
        generate_default_dataset()
    return pd.read_csv(CSV_PATH)

def validate_dataset():
    """Validates the schema and completeness of the dataset."""
    df = load_dataset()
    required_cols = {"Role", "Category", "DemandScore", "Skills"}
    assert required_cols.issubset(df.columns), f"Missing required columns in dataset. Expected: {required_cols}"
    assert len(df) >= 20, f"Dataset has only {len(df)} rows. Expected at least 20."
    assert not df["Role"].duplicated().any(), "Duplicate job roles found in dataset."
    assert not df.isnull().values.any(), "Missing/NaN values found in dataset."
    print("Dataset validation successful!")
    return True

if __name__ == "__main__":
    generate_default_dataset()
    validate_dataset()
