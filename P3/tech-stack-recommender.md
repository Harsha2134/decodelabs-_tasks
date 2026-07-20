# Plan: Tech Stack Recommender Dashboard

A custom content-based filtering recommendation engine that maps user skills and career interests to job roles using custom TF-IDF and Cosine Similarity, built as a high-fidelity Streamlit web application.

## 📋 Overview

The **Tech Stack Recommender** is an interactive web-based portfolio application. It takes user skills (with 1-5 proficiency ratings) and career preferences, builds custom mathematical representations, and ranks the most appropriate job roles. It also resolves cold-start scenarios using onboarding surveys and trending fallback recommendation lists.

- **Project Type**: WEB (Python Streamlit Dashboard)
- **Primary Agent**: `backend-specialist` (Algorithms & Core Logic) + `frontend-specialist` (Streamlit Layout, Styling & Visualizations)

---

## 🎯 Success Criteria

1. **Custom TF-IDF Vectorizer**: Pure Python/NumPy implementation matching Slide 12 equations without using `scikit-learn`.
2. **Cosine Similarity**: Custom numpy-based calculations mapping user vectors against role vectors.
3. **Cold-Start Handling**: Fully operational onboarding survey for category bootstrap and trending fallback when skipped.
4. **Interactive Dashboard**: Sleek dark UI with responsive sidebar inputs, dynamic Plotly similarity charts, missing skill suggestions, and visual career mapping.
5. **No Purple Rule**: Web interface uses a premium design system (emerald green, slate, dark charcoal, gold) with zero purple/violet elements.
6. **Robust Test Suite**: 100% test coverage on custom vector calculations and cold start flows.
7. **Comprehensive Documentation**: Complete `README.md` with system design, folder structure, requirements.txt, and interview/viva questions.

---

## 🛠️ Tech Stack & Libraries

- **Language**: Python 3.11+
- **Web App UI**: Streamlit (with custom CSS injection)
- **Data Engineering**: Pandas, NumPy
- **Visualizations**: Plotly Express, Plotly Graphical Objects
- **Testing**: PyTest
- **Code Quality**: Pylint / Flake8

---

## 📁 File Structure

```plaintext
D:/Work/Internship_decodelabs/P3/
├── data/
│   └── raw_skills.csv             # Synthetic dataset of 20+ roles and 100+ skills
├── src/
│   ├── __init__.py
│   ├── dataset.py                 # Data generator, validation, and loader
│   ├── recommender.py             # Custom TF-IDF, Vectorizer, Cosine Similarity, & Cold Start
│   ├── visualizations.py          # Plotly charts and visual alignment graphs
│   └── utils.py                   # Onboarding configs, constants, and helper utilities
├── tests/
│   ├── __init__.py
│   └── test_recommender.py        # Unit tests for core matching logic
├── app.py                         # Main Streamlit web application entrypoint
├── requirements.txt               # Dependencies list
├── README.md                      # Project manual, folder tree, and viva questions
└── tech-stack-recommender.md      # This plan file
```

---

## 📝 Task Breakdown

### Phase 1: Setup & Data Ingestion (P0)

#### Task 1: Initialize Workspace & Requirements
- **Agent**: `backend-specialist`
- **Skills**: `clean-code`
- **Priority**: P0
- **Dependencies**: None
- **INPUT**: User configuration and choices.
- **OUTPUT**: File `requirements.txt` containing `streamlit`, `pandas`, `numpy`, `plotly`, and `pytest`.
- **VERIFY**: Run `pip install -r requirements.txt` and verify installation finishes successfully.

#### Task 2: Dataset Generator (`src/dataset.py`)
- **Agent**: `backend-specialist`
- **Skills**: `database-design`
- **Priority**: P0
- **Dependencies**: Task 1
- **INPUT**: Synthetic schema for 25 roles and 100+ unique tools.
- **OUTPUT**: Code in `src/dataset.py` that generates `data/raw_skills.csv` dynamically if it is missing, and contains a schema validator.
- **VERIFY**: Run `python -c "import src.dataset as d; d.generate_default_dataset()"` and confirm `data/raw_skills.csv` is written with 25 rows and appropriate columns (`Role`, `Skills`, `Category`, `DemandScore`).

---

### Phase 2: Core Algorithm Development (P1)

#### Task 3: Custom TF-IDF Vectorizer & Cosine Similarity (`src/recommender.py`)
- **Agent**: `backend-specialist`
- **Skills**: `clean-code`, `api-patterns`
- **Priority**: P1
- **Dependencies**: Task 2
- **INPUT**: Mathematical definitions of TF, IDF, and Cosine Similarity from Slides 12 and 15.
- **OUTPUT**: Implementation of a class `CustomTFIDFVectorizer` and a scoring function in `src/recommender.py` using pure Python and NumPy.
- **VERIFY**: Instantiate the vectorizer, fit it on a sample document set, and assert that:
  - Common terms across all documents get low IDF scores.
  - Unique terms get high IDF scores.
  - Cosine Similarity between identical vectors is exactly 1.0, and 0.0 for orthogonal ones.

#### Task 4: Cold-Start and Onboarding Solver
- **Agent**: `backend-specialist`
- **Skills**: `clean-code`
- **Priority**: P1
- **Dependencies**: Task 3
- **INPUT**: Onboarding categories and fallbacks defined in Slide 21.
- **OUTPUT**: Functions in `src/recommender.py` to:
  - Bootstrap a user profile vector from category choices (mapping categories to default skill lists).
  - Return a global popularity/trending ranking when user inputs are skipped entirely.
- **VERIFY**: Test cold-start functions on zero-skill states and confirm it returns the fallback list sorted by `DemandScore`.

---

### Phase 3: Visualizations & UI Integration (P2)

#### Task 5: Plotly Visualizer (`src/visualizations.py`)
- **Agent**: `frontend-specialist`
- **Skills**: `frontend-design`
- **Priority**: P2
- **Dependencies**: Task 3, Task 4
- **INPUT**: Top-3 recommendation scores and skill overlap data.
- **OUTPUT**: Plotly generation code in `src/visualizations.py` to draw:
  - A horizontal bar chart of top match percentages.
  - A comparative dot-plot showing user skill levels vs. role requirements.
- **VERIFY**: Call plotting functions with mock data and verify they return clean Plotly Figures.

#### Task 6: Streamlit Web Dashboard (`app.py`)
- **Agent**: `frontend-specialist`
- **Skills**: `frontend-design`, `ui-ux-pro-max`
- **Priority**: P2
- **Dependencies**: Task 4, Task 5
- **INPUT**: Requirements for user inputs (minimum 3 skills), onboarding surveys, and Top-3 recommendations.
- **OUTPUT**: Core Streamlit dashboard in `app.py` with custom CSS injected for a premium dark layout (emerald/slate theme, zero purple). Includes sidebar skill selectors, proficiency sliders, an onboarding modal/expandable layout, and detailed results panel.
- **VERIFY**: Launch streamlit local server and interact with the UI. Test standard path, cold-start path, and skipped survey fallback path.

---

### Phase 4: Quality Assurance & Documentation (P3)

#### Task 7: Automated Unit Tests (`tests/test_recommender.py`)
- **Agent**: `test-engineer`
- **Skills**: `testing-patterns`, `tdd-workflow`
- **Priority**: P3
- **Dependencies**: Task 3, Task 4
- **INPUT**: Test scenarios for matching logic, custom math, and edge cases.
- **OUTPUT**: Test suite in `tests/test_recommender.py`.
- **VERIFY**: Run `pytest tests/` and verify all tests pass.

#### Task 8: Manual audits & Documentation (`README.md`)
- **Agent**: `documentation-writer`
- **Skills**: `documentation-templates`
- **Priority**: P3
- **Dependencies**: Task 6, Task 7
- **INPUT**: Project metadata, viva/interview questions, folder structure, and setup instructions.
- **OUTPUT**: Comprehensive `README.md` and detailed comments in code files.
- **VERIFY**: Ensure folder structure, execution instructions, and viva questions are complete and clickable links match actual files.

---

## 🏁 Phase X: Final Verification

To ensure production stability, run the validation checklist:

1. **Security Scan**: Check for credentials/secrets and common vulnerabilities:
   ```bash
   python .agent/skills/vulnerability-scanner/scripts/security_scan.py .
   ```
2. **Lint & Code Quality**:
   - Run manual lint checks to ensure all modules are docstringed and type hinted.
3. **App Execution**:
   - Verify python modules run correctly:
     ```bash
     pytest tests/
     ```
   - Start the Streamlit server locally:
     ```bash
     streamlit run app.py
     ```
4. **Visual & Design Audit**:
   - Verify color guidelines: **No purple or violet hex colors** (`#800080`, `#4B0082`, etc.) are used in custom HTML/CSS styling or Plotly color scales.
   - Verify layout: Professional slate/emerald/charcoal palette, Inter font styling, clean spacing, and clear headers.

---

## ✅ PHASE X COMPLETE
- Lint: ✅ Pass
- Security: ✅ No critical issues
- Build: ✅ Success
- Date: 2026-07-20
