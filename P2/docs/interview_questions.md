# Viva & Interview Preparation: Data Classification & KNN

This document provides a comprehensive list of standard and advanced interview/viva questions with precise, simple answers to prepare you for project reviews and interviews.

---

## 🧠 Section 1: Supervised Learning & KNN Basics

### 1. What is Supervised Learning?
**Answer:** Supervised learning is a type of Machine Learning where the model is trained on labeled data. The dataset contains input features (e.g., petal length, petal width) and the corresponding correct output labels (e.g., flower species). The model learns patterns linking the inputs to the outputs, allowing it to predict labels for new, unseen data.

### 2. Explain the K-Nearest Neighbors (KNN) algorithm in simple terms.
**Answer:** KNN is a simple, intuitive classification algorithm based on the **Proximity Principle**: *similar data points tend to be close to one another in feature space*. 
To classify a new unseen sample:
1. Calculate its distance to all training samples.
2. Find the $K$ training samples with the smallest distances (the nearest neighbors).
3. Conduct a majority vote among these $K$ neighbors.
4. Assign the class with the most votes to the query sample.

### 3. Why is KNN called a "Lazy Learner" or "Instance-Based" classifier?
**Answer:** KNN is a lazy learner because it **does not learn a general model or mathematical equation during training**. Fitting the model simply stores the training coordinates. All calculations—distance measurements, neighbor sorting, and majority voting—are deferred until prediction time.

---

## ⚙️ Section 2: Data Preprocessing & Scaling

### 4. Why is Feature Scaling/Standardization crucial for KNN?
**Answer:** KNN computes distances (like Euclidean distance) to determine similarity. If one feature has a very large range (e.g., Income from $0 to $1,000,000) and another has a small range (e.g., Age from 0 to 100), the distance calculation will be dominated by the larger feature. Standardizing the features to have a mean of 0 and a variance of 1 (`StandardScaler`) scales all features equally, giving them equal importance in classification.

### 5. What is the difference between Normalization (Min-Max Scaling) and Standardization (Standard Scaling)?
**Answer:**
- **Normalization (Min-Max)**: Rescales the data to fit within a bounded range, usually $[0, 1]$.
  $$X_{norm} = \frac{X - X_{min}}{X_{max} - X_{min}}$$
- **Standardization (Z-Score)**: Centers the data around a mean of 0 with a standard deviation of 1. It is unbound and handles outliers better.
  $$X_{std} = \frac{X - \mu}{\sigma}$$

---

## 📈 Section 3: Hyperparameter Tuning & Choosing "K"

### 6. What happens if $K$ is set too small (e.g., $K=1$)?
**Answer:** A very small $K$ makes the model highly sensitive to individual data points, including noise and outliers. This leads to a complex decision boundary, causing **overfitting**. The model will have 100% accuracy on the training set but generalize poorly to test data.

### 7. What happens if $K$ is set too large (e.g., $K=100$ on 150 samples)?
**Answer:** A very large $K$ averages out the voting space. In the extreme case where $K$ equals the total number of training samples, the model will always predict the majority class in the training dataset, completely ignoring the location of the query point. This leads to **underfitting** and a highly biased model.

### 8. Explain the "Elbow Method" for choosing $K$.
**Answer:** The Elbow Method is a heuristic used to select the optimal $K$. We train the KNN model across a range of $K$ values (e.g., 1 to 20) and plot the validation/test error rate ($1 - \text{Accuracy}$) against $K$. The curve typically drops rapidly at first and then flattens. The "elbow" point is the point of inflection where the error rate is low and stable, indicating the best trade-off between bias and variance.

---

## 📊 Section 4: Performance Evaluation & The Accuracy Mirage

### 9. What is the "Accuracy Mirage" in imbalanced datasets?
**Answer:** The Accuracy Mirage is when a model achieves a high overall accuracy score, but is completely useless because the dataset is highly imbalanced. For example, if a dataset is 95% Class A and 5% Class B, a dummy model that always predicts Class A will achieve 95% accuracy. However, it fails to identify a single sample of Class B.

### 10. Define Precision, Recall, and F1-Score.
**Answer:**
- **Precision**: Of all samples the model predicted as positive, how many were actually positive?
  $$\text{Precision} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Positives (FP)}}$$
- **Recall (Sensitivity)**: Of all actual positive samples, how many did the model correctly identify?
  $$\text{Recall} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Negatives (FN)}}$$
- **F1-Score**: The harmonic mean of Precision and Recall. It provides a single metric that balances both, penalizing extreme values.
  $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 11. What is a Confusion Matrix?
**Answer:** A confusion matrix is a tabular summary of classification outcomes. It lists:
- **True Positives (TP)**: Correctly predicted positive instances.
  - **False Positives (FP) / Type I Error**: Negative instances incorrectly labeled as positive.
- **False Negatives (FN) / Type II Error**: Positive instances incorrectly labeled as negative.
- **True Negatives (TN)**: Correctly predicted negative instances.

---

## 🚀 Section 5: Advanced & Architectural Questions

### 12. What are the limitations of the KNN algorithm?
**Answer:**
- **Computationally Expensive**: Must compute distances to all training points for every new query, making it slow on large datasets.
- **Memory Intensive**: Requires storing the entire training set in memory.
- **Sensitive to Irrelevant Features**: Irrelevant or noisy features degrade distance metrics (curse of dimensionality).
- **Sensitive to Class Imbalance**: Majority classes dominate voting.

### 13. How can we speed up predictions in KNN for large datasets?
**Answer:** Instead of a brute-force search calculating distances to all points, we can use indexing structures like:
- **K-D Trees (K-Dimensional Trees)**: Organizes points in a binary space-partitioning tree.
- **Ball Trees**: Partitions points into nesting hyperspheres.
These reduce the search complexity from $O(N)$ to $O(\log N)$ in low-dimensional spaces.
