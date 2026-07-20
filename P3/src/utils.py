"""
Utility module for the Tech Stack Recommender.
Contains category-to-skills mapping and list of all unique skills in the dataset.
"""

# Maps categories to a baseline set of skills to bootstrap the user profile during onboarding
CATEGORY_SKILLS_MAP = {
    "Data Science & AI": [
        "Python", "SQL", "Machine Learning", "Data Analysis", 
        "Scikit-learn", "TensorFlow", "PyTorch", "Pandas", "NumPy", "Jupyter", "Statistics"
    ],
    "Software Engineering": [
        "JavaScript", "TypeScript", "React", "HTML5", "CSS3", 
        "Tailwind CSS", "Git", "REST APIs", "Node.js", "Java", "Python", "C++", "Next.js"
    ],
    "Cloud & DevOps": [
        "AWS", "Docker", "Kubernetes", "Jenkins", "Terraform", 
        "Ansible", "Git", "Linux", "Bash", "CI/CD", "Prometheus", "Grafana"
    ],
    "Cybersecurity": [
        "Linux", "Security Auditing", "Wireshark", "Snort", "Cryptography", 
        "Network Security", "Python", "Nmap", "Penetration Testing", "IAM", "OWASP"
    ],
    "Quality Assurance": [
        "Java", "Python", "Selenium", "PyTest", "Cypress", "Playwright", 
        "Git", "CI/CD", "Postman"
    ],
    "Database & Systems": [
        "SQL", "MySQL", "PostgreSQL", "Database Tuning", "Linux", 
        "Bash", "Redis", "Shell Scripting", "System Administration", "Active Directory"
    ],
    "Business & Analytics": [
        "Excel", "SQL", "Tableau", "PowerBI", "Data Analysis", 
        "Agile", "Scrum", "Communication", "Requirements Gathering"
    ]
}

# The unique skills extracted from the dataset vocabulary
ALL_SKILLS = sorted([
    "Agile", "Assembly", "Active Directory", "Adobe XD", "Airflow", "Algorithms", 
    "Ansible", "AWS", "Azure", "Backup Recovery", "Bash", "Spring Boot", 
    "Business Analyst", "C", "C++", "CI/CD", "Cloud Design", "Cloud Security", 
    "CloudFormation", "Cloud Migration", "Communication", "Computer Vision", 
    "Cryptography", "CSS3", "CUDA", "Cypress", "Dart", "Data Analysis", 
    "Database Tuning", "Data Structures", "Deep Learning", "Django", "Docker", 
    "DVC", "Enterprise Architecture", "Excel", "Express", "FastAPI", "Figma", 
    "Firewall Administration", "Firmware", "Flask", "Flutter", "GCP", "Git", 
    "Gradle", "Grafana", "gRPC", "Hadoop", "HTML5", "HuggingFace", "IAM", 
    "Information Security", "iOS SDK", "Xcode", "Java", "JavaScript", "Jenkins", 
    "Jest", "JIRA", "Jupyter", "Kafka", "Kanban", "Kotlin", "Kubeflow", 
    "Kubernetes", "Linux", "Manual Testing", "Matplotlib", "Microcontrollers", 
    "Microservices", "MLflow", "MLOps", "MongoDB", "MySQL", "Next.js", "Nginx", 
    "NLP", "Nmap", "NPM", "NumPy", "Object-Oriented Design", "OpenAI", 
    "Oracle", "OWASP", "Pandas", "Penetration Testing", "Playwright", "PostgreSQL", 
    "Postman", "PowerBI", "PowerShell", "Prometheus", "PyTest", "Python", 
    "PyTorch", "R", "React", "React Native", "Redis", "Redux", "REST APIs", 
    "RTOS", "Scikit-learn", "Scrum", "Security Auditing", "Selenium", "SIEM", 
    "Splunk", "SQL", "Statistics", "Swift", "System Design", "Tableau", 
    "Tailwind CSS", "TensorFlow", "Terraform", "Threat Modeling", "TypeScript", 
    "UI/UX", "User Stories", "Vite", "Web Accessibility", "Webpack", "Wireshark", 
    "Windows Server"
])
