# AI Project 2: Data Classification using K-Nearest Neighbors (KNN)

Welcome to the **Data Classification using AI** training project, developed exactly according to the requirements of the **DecodeLabs** Industrial Training Program (Project 2).

This project implements a complete, end-to-end Supervised Learning pipeline on the classic **Iris Flower Benchmark** dataset. It includes:
1. **Core Processing Pipeline**: Ingestion, caching, stratified splitting, and standardization/scaling.
2. **Dual Model Implementations**: Scikit-Learn standard baseline and a Custom KNN from scratch using NumPy to demonstrate algorithmic logic.
3. **Diagnostic Demo (Accuracy Mirage)**: A hands-on script illustrating why accuracy alone is deceptive in imbalanced datasets, comparing results against a dummy classifier.
4. **Interactive Dashboard**: A beautiful, dark-themed Streamlit application featuring live sliders, metrics charts, elbow curve analysis, scaling comparisons, and 2D spatial decision boundaries.
5. **Quality Assurance**: Unit tests with 100% pass rates, Windows WDAC-compatible execution, and comprehensive interview preparation documentation.

---

## 📂 Project Structure

```text
D:\Work\Internship_decodelabs\P2\
├── data-classification-knn.md    # Master project plan and breakdown
├── requirements.txt              # Package dependencies manifest
├── README.md                     # Main setup and instruction guide (this file)
├── run_app.bat                   # One-click Windows batch launcher for Streamlit
├── data/
│   └── iris.csv                  # Cached local Iris dataset (auto-generated)
├── src/
│   ├── __init__.py
│   ├── data_utils.py             # Data ingestion, Z-score scaling, shuffling & splitting
│   ├── custom_knn.py             # Custom NumPy KNN classifier from scratch
│   ├── model_pipeline.py         # Sklearn vs. Custom KNN comparative runner
│   ├── imbalance_demo.py         # Imbalanced dataset & "Accuracy Mirage" demo
│   └── app.py                    # Streamlit interactive dashboard UI
├── tests/
│   ├── __init__.py
│   └── test_knn.py               # Pytest unit tests for all modules
└── docs/
    └── interview_questions.md    # Comprehensive Viva / Interview Q&A guide
```

---

## 🧠 Core Scientific Concepts & Mathematical Foundations

### 1. The Proximity Principle (KNN distance)
KNN classifies new query instances by finding the closest coordinates in the feature space. The default metric is **Euclidean Distance**:
$$d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$
- **K selection**: $K$ represents the number of neighbors voting. A small $K$ (e.g., $K=1$) fits noise (**overfitting**). A large $K$ (e.g., $K=100$) dilutes spatial accuracy (**underfitting**).

### 2. The Gatekeeper: Z-Score Standardization
Without scaling, features with wider ranges dominate the distance calculation. Standard scaling maps each feature to have a mean ($\mu$) of 0 and standard deviation ($\sigma$) of 1:
$$z = \frac{x - \mu}{\sigma}$$

### 3. The Accuracy Mirage & Alternative Metrics
In highly skewed or imbalanced datasets (e.g., 90% Class A, 10% Class B), predicting "Class A" all the time yields **90% accuracy** despite being useless. To inspect model diagnostics:
- **Precision**: Measures true positive rate among all positive predictions:
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
- **Recall**: Measures true positive rate among all actual positive samples:
  $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
- **F1-Score**: Harmonic mean of Precision and Recall:
  $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## 🛠️ Step-by-Step Installation & Setup

### 1. Initialize Python Environment
Make sure Python 3.9+ is installed. Open a PowerShell/Terminal window in the project root folder `D:\Work\Internship_decodelabs\P2` and run:

```powershell
# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On UNIX/macOS:
source .venv/bin/activate
```

### 2. Install Project Dependencies
Install the required libraries:
```powershell
.venv\Scripts\pip.exe install -r requirements.txt
```

---

## 🚀 Execution & Verification Guides

### 1. Run Automated Unit Tests (Verify Logic)
Run the test suite. *Note: We execute via `python -m pytest` to prevent Windows Application Control blocks on the unsigned `pytest.exe` script binary.*
```powershell
.venv\Scripts\python.exe -m pytest tests/
```
*(Verify that all 4 tests pass successfully).*

### 2. Run Model Comparison Pipeline
Evaluate the Custom KNN vs. Scikit-Learn models on training time, execution latency, and classification metrics:
```powershell
.venv\Scripts\python.exe src/model_pipeline.py
```

### 3. Run Accuracy Mirage (Imbalance Demonstration)
Inspect the comparative diagnostic analysis highlighting the hazard of relying on accuracy alone when class distribution is skewed:
```powershell
.venv\Scripts\python.exe src/imbalance_demo.py
```

### 4. Run the Streamlit Dashboard (Aesthetic UI)
Double-click `run_app.bat` or run:
```powershell
.venv\Scripts\python.exe -m streamlit run src/app.py
```
This launches the web dashboard in your default browser at **`http://localhost:8501`**.

---

## 🌟 Viva & Interview Preparation
For an extensive set of 13 interview questions detailing bias-variance trade-offs, standard scaling, and the Accuracy Mirage, review [interview_questions.md](file:///D:/Work/Internship_decodelabs/P2/docs/interview_questions.md).
