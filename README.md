# Decodelabs Internship Tasks

This repository contains my completed tasks for the **Decodelabs Internship**. Each task is organized in its own directory, complete with source code, documentation, and unit tests.

---

## 📂 Repository Structure

Each folder contains a standalone project addressing a specific internship task:

| Folder | Task Name | Project Type | Description |
| :--- | :--- | :--- | :--- |
| **[P1](./P1)** | **Rule-Based Chatbot** | Backend (Python CLI) | A deterministic, dictionary-based chatbot with intent matching, fallback handling, and unit tests. |
| **[P2](./P2)** | **KNN Iris Classification** | Web App & ML (Streamlit) | An interactive AI dashboard comparing a custom NumPy KNN implementation with `scikit-learn`, demonstrating the "Accuracy Mirage". |
| **[P3](./P3)** | **Tech Stack Recommender** | Web App & NLP (Streamlit) | A content-based filtering recommendation engine mapping user skills/interests to career paths using custom TF-IDF & Cosine Similarity. |

---

## 🛠️ Tasks Overview

### 1️⃣ [Task 1: Rule-Based Chatbot](./P1)
- **Objective**: Design a deterministic, rule-based chatbot using Python's standard library.
- **Key Features**:
  - Uses $O(1)$ dictionary lookups for fast intent-response mapping (avoids `if-elif` chains).
  - Sanitizes user input (stripping whitespace, lowercasing).
  - Handles custom fallbacks and exit instructions.
  - Includes a comprehensive automated test suite.
- **Run Command**:
  ```bash
  python P1/chatbot.py
  ```

### 2️⃣ [Task 2: KNN Iris Classification](./P2)
- **Objective**: Train a K-Nearest Neighbors classifier on the Iris dataset and display metrics on a Streamlit dashboard.
- **Key Features**:
  - Custom mathematical implementation of KNN using NumPy compared side-by-side with Scikit-learn.
  - Imbalanced dataset simulation to demonstrate and explain the **Accuracy Mirage** (Accuracy vs. F1-score).
  - Premium Dark UI styling without browser default styles.
  - Diagnostic charts showing nearest neighbors and classification boundaries.
- **Run Command**:
  ```bash
  pip install -r P2/requirements.txt
  streamlit run P2/app.py  # (or run the app launcher)
  ```

### 3️⃣ [Task 3: Tech Stack Recommender](./P3)
- **Objective**: Build a content-based recommender dashboard that maps student skills to engineering roles.
- **Key Features**:
  - Pure Python/NumPy TF-IDF vectorizer and Cosine Similarity calculation (no Scikit-learn).
  - Handles "cold-start" situations via onboarding surveys and trending fallback lists.
  - Sleek, premium dark UI matching professional design systems (emerald green, slate, dark charcoal).
  - Shows custom skill gap recommendations and interactive similarity charts.
- **Run Command**:
  ```bash
  pip install -r P3/requirements.txt
  streamlit run P3/app.py
  ```

---

## 🚀 Getting Started

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Harsha2134/decodelabs-_tasks.git
   cd decodelabs-_tasks
   ```

2. **Navigate to a Task Folder**:
   Each folder has its own `README.md` file with specific installation and execution instructions. For example, for Task 1:
   ```bash
   cd P1
   python chatbot.py
   ```

---

✨ *Completed as part of the Decodelabs Internship program.*
