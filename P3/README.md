# Tech Stack Recommender: AI Recommendation Logic (Project 3)

Welcome to the **Tech Stack Recommender & Digital Matchmaker**! This project is the definitive milestone for Project 3 in the DecodeLabs Industrial Training track. It implements a custom, scikit-learn-free recommendation system utilizing **Content-Based Filtering**, custom **TF-IDF Weighting**, and **Cosine Similarity** to match a user's skills and interests with professional roles.

---

## 📁 Folder Structure

```plaintext
D:/Work/Internship_decodelabs/P3/
├── data/
│   └── raw_skills.csv             # Generated synthetic dataset of 25 roles and 100+ unique skills
├── src/
│   ├── __init__.py                # Package marker
│   ├── dataset.py                 # Data generator, schema validator, and loader
│   ├── recommender.py             # Custom TF-IDF, Cosine Similarity, and Cold-Start bypass logic
│   ├── visualizations.py          # Interactive Plotly alignment and similarity charts
│   └── utils.py                   # Onboarding maps and unique skills configuration
├── tests/
│   ├── __init__.py                # Package marker
│   └── test_recommender.py        # Automated PyTest unit tests
├── app.py                         # Main Streamlit web application dashboard
├── requirements.txt               # Project dependency package requirements
├── README.md                      # This comprehensive project documentation
└── tech-stack-recommender.md      # Executable planning and verification document
```

---

## 🧠 AI Concepts Explained Simply

### 1. The IPO Architecture
Every professional AI recommendation system processes information in a 4-step pipeline structured around the Input-Process-Output model:
* **Input (Ingestion)**: The user provides their skill set and ratings (from 1 to 5).
* **Process (Scoring & Sorting)**: The system maps skills into vectors, applies TF-IDF weights, calculates Cosine Similarity against all job roles, and sorts the matches in descending order.
* **Output (Filtering)**: The engine filters and presents the **Top-3 matches** to prevent choice overload.

### 2. What is Content-Based Filtering?
Content-Based Filtering recommends items based on their intrinsic attributes (features) rather than other users' behaviors. In this project, the "items" are **Job Roles**, and their features are the **skills and technologies** required to do them. It is highly robust because it does not require a massive historical user interaction history to make suggestions.

### 3. Vector Mapping & Shared Vocabulary Space
Computers don't understand words like "Python" or "Kubernetes"; they understand numbers. We create a **Shared Vocabulary Space** (a list of all unique skills in the dataset). Each job role is represented as a numerical vector, where the dimension matches the size of the vocabulary. A value of `0` means the skill is not required, while a value greater than `0` represents its TF-IDF weight.

### 4. Custom TF-IDF Weighting
* **Term Frequency (TF)**: Assumes that terms appearing more frequently within a specific item are highly representative.
  * For job roles, we divide the count of a skill (1) by the total number of skills required for that role:
    $$TF_{role}(t) = \frac{1}{\text{Total skills in role}}$$
  * For users, we normalize their 1-5 ratings to prevent scale inflation:
    $$TF_{user}(t) = \frac{\text{Rating}(t)}{\sum \text{All User Ratings}}$$
* **Inverse Document Frequency (IDF)**: Penalizes common, generic skills (like "Git" or "SQL" which appear in many roles) and rewards rare, highly specific skills (like "TensorFlow" or "Kubernetes"):
  $$IDF(t) = \log\left( \frac{\text{Total Documents}}{\text{Documents containing term } t} \right)$$
* **TF-IDF**: The final weight of a skill is:
  $$TF\text{-}IDF(t) = TF(t) \times IDF(t)$$

### 5. Cosine Similarity vs. Euclidean Distance
* **Euclidean Distance** measures the straight-line distance between two points. However, it fails at scale because it is highly sensitive to the *magnitude* of the vectors (e.g., matching a role with a massive skill list vs. one with a short synopsis).
* **Cosine Similarity** resolves this by measuring the **angle** between the two vectors, focusing strictly on the *direction* of interests rather than length:
  $$\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum A_i B_i}{\sqrt{\sum A_i^2} \sqrt{\sum B_i^2}}$$
  Since all TF-IDF values are non-negative, the similarity ranges from `0.0` (completely orthogonal, zero overlap) to `1.0` (perfectly aligned).

### 6. Bypassing the Cold Start Problem
A **Cold Start** occurs when a new entity enters the system and similarity mathematics output zero:
* **User Cold Start**: A new user with no skills selected gets a vector of zeros, resulting in a similarity score of zero.
* **Onboarding Surveys**: We bypass this by letting the user select broad categories (e.g., "Data Science & AI"). We then bootstrap an initial profile with default skills rated at level 3.
* **Trending Fallbacks**: If the user skips onboarding, we fall back to the most popular/trending roles sorted by their global `DemandScore`.

---

## 🚀 Setup & Execution Guide

### 1. Installation
Install the required python packages:
```bash
pip install -r requirements.txt
```

### 2. Generating the Dataset
The application automatically generates the dataset on startup, but you can generate it manually using:
```bash
python src/dataset.py
```
This generates the CSV dataset `data/raw_skills.csv` and runs schema validation.

### 3. Launching the Web Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```
This will start a local server (typically at `http://localhost:8501`) and open the dashboard in your web browser.

### 4. Running Automated Tests
Run the unit test suite using PyTest:
```bash
python -m pytest tests/
```
All tests verify custom TF-IDF calculations, cosine math, and cold-start fallbacks.

---

## 👩‍💻 Testing Examples

### Automated Test Output
Running `python -m pytest tests/` will display output confirming the mathematical accuracy of our algorithms:
```plaintext
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.0.3, pluggy-1.6.0
rootdir: D:\Work\Internship_decodelabs\P3
collected 4 items

tests\test_recommender.py ....                                           [100%]

============================== 4 passed in 1.12s ==============================
```

### Manual Testing Scenarios to Run in the UI
1. **Scenario 1: Direct Matching (Standard Path)**
   * In the sidebar, select **Python**, **SQL**, and **Machine Learning**.
   * Set Python to 5, SQL to 4, and Machine Learning to 5.
   * *Expected Output*: The matchmaker calculates custom cosine similarity. **Data Scientist** should appear as the top match (with ~90%+ similarity score). You will see interactive bar charts and skill overlap details showing matching and missing skills.
2. **Scenario 2: User Cold-Start (Skipped Survey)**
   * Clear all selected skills in the sidebar.
   * *Expected Output*: The UI displays a warning about User Cold-Start. It activates the **Trending Fallbacks** bypass, rendering the Top-3 roles sorted by global popularity (e.g., Machine Learning Engineer, Data Scientist, DevOps Engineer).
3. **Scenario 3: User Cold-Start (Category Onboarding)**
   * Clear all selected skills.
   * In the onboarding survey card, select **Cloud & DevOps** and click "Start Matching Engine".
   * *Expected Output*: The matching engine bypasses the cold start, bootstraps skills (AWS, Docker, Kubernetes, etc.) at proficiency level 3, and recommends **DevOps Engineer** as the top match.

---

## 💬 Mock Interview Questions (with Answer Guidelines)

### Q1: What is the primary difference between Content-Based Filtering and Collaborative Filtering?
* **Answer Guideline**: Content-Based Filtering relies on the features of items and user profiles (e.g., matching a job role's required skills with a user's skills). Collaborative Filtering relies on community behaviors and historical interaction matrices ("users who liked this also liked that"). Content-Based is robust against the item cold-start problem but can lead to a "filter bubble" (no serendipitous discoveries).

### Q2: Why do we use TF-IDF instead of simple binary (1s and 0s) overlap matching?
* **Answer Guideline**: Binary matching treats generic skills (like "Git" or "SQL", which almost every developer has) with the same importance as highly specific, descriptive skills (like "PyTorch" or "Terraform"). TF-IDF solves this by using IDF to discount common terms across the document corpus, giving rare terms a much higher impact on the final similarity scores.

### Q3: Why is Cosine Similarity preferred over Euclidean Distance for text and vector recommendations?
* **Answer Guideline**: Euclidean Distance measures absolute geometric distance and is highly sensitive to vector length/magnitude. If two job roles share identical skill structures, but one lists 20 skills and the other lists 5, their Euclidean distance will be very large. Cosine Similarity measures the angle (orientation) between vectors, rendering it length-invariant.

### Q4: How does your implementation handle a User Cold-Start scenario?
* **Answer Guideline**: We implement two bypass strategies: 
  1. An onboarding survey where the user selects broad categories of interest, from which we bootstrap default skills at a baseline proficiency (level 3).
  2. A trending fallback list that suggests top career paths based on their global industry demand score.

### Q5: Why is it important to normalize user rating vectors in TF-IDF?
* **Answer Guideline**: If user A rates their skills as 5, 5, 5 and user B rates theirs as 1, 1, 1, they have the exact same ratio of interest, but different vector magnitudes. Normalizing the User TF (dividing each rating by the sum of all ratings) ensures that their interest profile matches the same direction in vector space regardless of whether they are conservative or generous with their self-ratings.

---

## 🎓 Viva Voce Questions (with Answer Guidelines)

### Q1: Can you explain the mathematical formula for IDF and how it acts as a dampener?
* **Answer Guideline**: The IDF formula is $IDF(t) = \log(N / df(t))$, where $N$ is total documents and $df(t)$ is document frequency of term $t$. The logarithm acts as a dampener, ensuring that the penalty for high-frequency words scales logarithmically rather than linearly, keeping the output values mathematically comparable.

### Q2: What happens to a term's IDF score if it appears in every single document in your dataset?
* **Answer Guideline**: If a term appears in all documents, $df(t) = N$. The fraction is $N / N = 1$, and $\log(1) = 0$. The IDF score becomes `0.0`. This is mathematically correct because a skill required by every single role has zero predictive power for distinguishing between different roles.

### Q3: How did you implement TF-IDF and Cosine Similarity without external ML libraries like Scikit-Learn?
* **Answer Guideline**: I built a custom Python class `CustomTFIDFVectorizer` using NumPy. It fits the corpus by compiling unique vocabulary and computing document frequencies manually, and calculates the dot product and Euclidean norm using numpy functions (`np.dot` and `np.linalg.norm`) to compute cosine similarity manually.

### Q4: What is the vocabulary space in your recommendation engine, and what is its dimension?
* **Answer Guideline**: The vocabulary space is the set of all unique skills across all job roles in our dataset. In our implementation, it contains about 100+ unique skills. The dimension of each role and user vector is equal to the size of this vocabulary (e.g., a 1D vector of length 110).

### Q5: How would you evaluate the accuracy of your recommendation system?
* **Answer Guideline**: Since this is an unsupervised matching model, evaluation is typically done using:
  1. *Information Retrieval Metrics*: Precision@K and Recall@K using synthetic user queries.
  2. *User Satisfaction surveys* (qualitative feedback).
  3. *Coverage metrics*: ensuring that the model does not suffer from catalog bias (recommending only 1 or 2 popular roles).

---

## 💡 Mentor's Suggested Improvements for DecodeLabs Extensions

To elevate this project to a commercial-grade, professional level:
1. **Hybrid Architecture**: Integrate collaborative filtering by keeping track of anonymized profile searches and ratings. This will allow the engine to recommend roles based on what "similar developers" are learning.
2. **Dynamic Skill Extraction (NLP/LLM)**: Replace static skill selection with a natural language text box where users can paste their resumes. Use regex, SpaCy, or Gemini API to parse and extract skills dynamically into the shared vocabulary space.
3. **Vector Database Integration**: Instead of matching in-memory using NumPy, store the role embeddings in a vector database like **ChromaDB** or **Pinecone** for sub-millisecond query search speeds at enterprise scale.
4. **Learning Path Roadmap Generator**: Extend the missing skill output to automatically generate a step-by-step learning roadmap (e.g., linking directly to tutorials or documentation for missing tools like Docker or Terraform).
