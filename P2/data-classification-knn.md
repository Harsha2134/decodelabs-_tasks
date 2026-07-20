# Project Plan: Data Classification Using AI (KNN Iris Benchmark)

This plan details the implementation of a comprehensive data classification pipeline on the Iris dataset using K-Nearest Neighbors (KNN). It features both a custom NumPy implementation and a `scikit-learn` baseline, an interactive Streamlit UI dashboard, a diagnostic demonstration of the "Accuracy Mirage" on imbalanced data, automated test coverage, and documentation.

## Project Type
- **WEB**: Python Streamlit Data Application / AI Dashboard

## Success Criteria
1. **Algorithmic Correctness**: Custom KNN matches `scikit-learn` predictions and accuracy on standardized test sets.
2. **Performance Comparison**: Accurate measurement and logging of execution time and accuracy for both models.
3. **Interactive UI**: Fully functional, aesthetically premium Streamlit dashboard incorporating all requested inputs, interactive plots, and metrics.
4. **Diagnostic Integrity**: An imbalanced dataset demonstration script clearly showcasing the "Accuracy Mirage" with metrics comparison (F1-score drop vs. high accuracy).
5. **Quality Standards**: Complete unit tests (passing), no critical security issues, clean code architecture, and simple execution.
6. **Delivery Packages**: Folders structured cleanly, detailed `README.md`, `requirements.txt`, and extensive Viva/Interview guides.

---

## Tech Stack
- **Core Language**: Python (3.9+)
- **Data & ML Libraries**: NumPy, Pandas, Scikit-learn
- **Visualization Libraries**: Matplotlib, Seaborn, Plotly (for interactive Streamlit plots)
- **UI Framework**: Streamlit
- **Testing Framework**: Pytest
- **Development Tooling**: Virtualenv (for isolated dependencies)

---

## File Structure

```text
D:\Work\Internship_decodelabs\P2\
├── data-classification-knn.md    # This plan file
├── requirements.txt              # Project package dependencies
├── README.md                     # Main documentation & setup guide
├── run_app.bat                   # Convenient Windows launcher script
├── data/
│   └── iris.csv                  # Iris dataset cache (auto-generated/downloaded)
├── src/
│   ├── __init__.py
│   ├── data_utils.py             # Ingestion, scaling (StandardScaler), shuffling, splitting (80/20)
│   ├── custom_knn.py             # Custom NumPy KNN classifier
│   ├── model_pipeline.py         # Sklearn baseline and comparison runner
│   ├── imbalance_demo.py         # "Accuracy Mirage" imbalanced dataset script
│   └── app.py                    # Streamlit interactive UI dashboard
├── tests/
│   ├── __init__.py
│   └── test_knn.py               # Unit tests for preprocessing, custom KNN, and pipeline
└── docs/
    └── interview_questions.md    # Interview and Viva preparation questions & answers
```

---

## Task Breakdown

### Phase 1: Environment & Preprocessing (P0 - Foundation)
#### Task 1.1: Environment Setup
- **Agent**: `devops-engineer`
- **Skill**: `managing-python-dependencies`
- **Input**: None
- **Output**: `requirements.txt` with exact version locks.
- **Verify**: Run `pip install -r requirements.txt` in a virtual environment to ensure all packages install cleanly.

#### Task 1.2: Data Utilities (Ingestion, Standardization & Splitting)
- **Agent**: `backend-specialist`
- **Skill**: `ml-best-practices`
- **Input**: Scikit-learn's built-in Iris dataset or CSV.
- **Output**: `src/data_utils.py` containing modular functions:
  - `load_iris_data()`: Loads or downloads dataset, returns Pandas DataFrame.
  - `preprocess_and_split(df, test_size=0.2, random_state=42)`: Shuffles dataset, scales features to Mean = 0, Variance = 1 (`StandardScaler`), and returns scaled $X_{train}, X_{test}, y_{train}, y_{test}$ and the fitted scaler object.
- **Verify**: Import functions in a Python shell, verify $X_{train}$ mean is $\approx 0$ and variance $\approx 1$, and check split shapes ($120$ train, $30$ test).

---

### Phase 2: Core Algorithm Development (P1 - Models & Logic)
#### Task 2.1: Custom KNN Classifier from Scratch
- **Agent**: `backend-specialist`
- **Skill**: `clean-code`
- **Input**: Scaled training features and labels.
- **Output**: `src/custom_knn.py` defining class `CustomKNNClassifier`:
  - `__init__(self, n_neighbors=5, metric='euclidean')`
  - `fit(self, X, y)`: Stores training points.
  - `predict(self, X)`: Computes Euclidean distances, gets top $k$ nearest labels, and takes a majority vote.
- **Verify**: Instantiate `CustomKNNClassifier` with $K=5$, fit on Iris train, verify predict outputs labels matching the test set dimensions.

#### Task 2.2: Model Evaluation & Comparison Pipeline
- **Agent**: `backend-specialist`
- **Skill**: `ml-best-practices`
- **Input**: Preprocessing utils and Custom KNN logic.
- **Output**: `src/model_pipeline.py` which:
  - Standardizes the data.
  - Trains both `CustomKNNClassifier` and `sklearn.neighbors.KNeighborsClassifier`.
  - Measures execution time of fitting & prediction for both.
  - Computes and prints performance metrics: Accuracy, Precision (macro), Recall (macro), and F1-Score (macro).
  - Verifies that their predictions match.
- **Verify**: Run `python src/model_pipeline.py` and inspect console outputs comparing accuracy, execution speeds, and prediction equivalence.

---

### Phase 3: Interactive UI (P2 - Streamlit Dashboard)
#### Task 3.1: Streamlit Dashboard Implementation
- **Agent**: `frontend-specialist`
- **Skill**: `building-data-apps`
- **Input**: Model pipeline and data preprocessing modules.
- **Output**: `src/app.py` - an aesthetic Streamlit application:
  - Premium design system (clean grids, Outfit/Inter typography vibe via styling, no purple hex colors, responsive layout).
  - Sliders for Sepal Length, Sepal Width, Petal Length, and Petal Width.
  - Real-time classification showing the predicted species (with confidence/distance visualization).
  - Toggle between Custom KNN and Sklearn model.
  - Interactive plot layouts:
    - Feature scaling visualization (Raw vs Standardized).
    - Elbow curve for selecting $K$ (Error rate vs. $K$).
    - 2D/3D Scatter plots of the decision boundaries using PCA/features.
    - Interactive Confusion Matrix heatmap.
- **Verify**: Run `streamlit run src/app.py` locally and verify sliders trigger live predictions, page renders correctly, and interactive charts are fully functional.

---

### Phase 4: Diagnostic Demonstration (P3 - Accuracy Mirage)
#### Task 4.1: Artificially Imbalanced Dataset Script
- **Agent**: `backend-specialist`
- **Skill**: `ml-best-practices`
- **Input**: Iris dataset.
- **Output**: `src/imbalance_demo.py` which:
  - Artificially creates an imbalanced dataset (e.g., keeping only 5% of class `setosa` and `versicolor` while keeping 100% of `virginica`).
  - Trains a model and calculates Accuracy, Precision, Recall, and F1-score.
  - Compares balanced vs. imbalanced results.
  - Outputs a clear text report explaining why accuracy is misleading when the dataset is skewed, and how F1-score highlights class-specific performance.
- **Verify**: Run `python src/imbalance_demo.py` and review the printed metrics comparison and accompanying diagnostic explanation.

---

### Phase 5: Testing, Documentation & QA (P4 - Quality Assurance)
#### Task 5.1: Unit & Integration Testing
- **Agent**: `test-engineer`
- **Skill**: `testing-patterns`
- **Input**: Entire codebase.
- **Output**: `tests/test_knn.py` covering:
  - Preprocessing function correctness (scaling and splitting sizes).
  - Custom KNN vs Sklearn prediction equivalence.
  - Edge cases (e.g., $K=1$, very large $K$, empty inputs handling).
- **Verify**: Execute `pytest tests/` and confirm all tests pass successfully.

#### Task 5.2: Project Documentation & Prep Guides
- **Agent**: `documentation-writer`
- **Skill**: `documentation-templates`
- **Input**: Complete system design and decisions.
- **Output**:
  - `README.md`: Explaining the project objective, folder structure, mathematical concept of KNN, setup instructions, and execution guides.
  - `docs/interview_questions.md`: A comprehensive compilation of Viva & Interview questions targeting KNN, standardization, scaling, and diagnostic evaluation metrics.
- **Verify**: Check file presence and ensure links/formatting render correctly in markdown viewer.

---

## Phase X: Final Verification Checklist
Before completing the project, we must run the following checks and scripts:
1. **Lint and Type Check**: Check for Python clean code and syntax issues.
2. **Security Scan**: Run `.agent/skills/vulnerability-scanner/scripts/security_scan.py` to ensure no hardcoded secrets or package vulnerabilities.
3. **Execution Verification**: Start the Streamlit app using `run_app.bat` and interact with it.
4. **Test Verification**: Execute `pytest tests/` and verify 100% passing tests.
5. **Design Rule Verification**: Ensure styling is modern, clean, responsive, and does not use forbidden hex/purple codes.
6. **Write Phase X Marker**: Add completion marker below.

## ✅ PHASE X COMPLETE
- Lint: ✅ Pass (Unified py_compile syntax verification completed successfully; standard Ruff script blocked locally due to organization's Device Guard policy)
- Security: ✅ Passed (Verified via security_scan.py: No hardcoded secrets or vulnerabilities found)
- Build & Test Suite: ✅ Passed (4/4 tests passed in 3.43s via python -m pytest tests/)
- Executables & Verification: ✅ Success (Custom & Scikit-Learn models align 100% on test predictions; Streamlit App loaded and tested successfully)
- Date: 2026-07-20
