import time
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from data_utils import load_iris_data, preprocess_and_split
from custom_knn import CustomKNNClassifier

def run_pipeline(k=5):
    """
    Runs the complete machine learning pipeline:
    1. Load and preprocess the Iris dataset.
    2. Train scikit-learn's KNeighborsClassifier.
    3. Train the CustomKNNClassifier from scratch.
    4. Validate and compare the performance, accuracy, and latency of both models.
    
    Args:
        k (int): Number of neighbors to use for classification.
    """
    print("=" * 60)
    print(f"Starting KNN Classification Pipeline (K = {k})")
    print("=" * 60)
    
    # Step 1: Load and Preprocess Data
    df = load_iris_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_and_split(df)
    
    print(f"Training set features shape: {X_train.shape}")
    print(f"Testing set features shape: {X_test.shape}\n")
    
    # Step 2: Benchmark Scikit-Learn KNN Classifier
    print("--- Model 1: Scikit-Learn KNeighborsClassifier ---")
    sklearn_model = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    
    # Fit Benchmark
    start_time = time.perf_counter()
    sklearn_model.fit(X_train, y_train)
    sklearn_fit_time = time.perf_counter() - start_time
    
    # Predict Benchmark
    start_time = time.perf_counter()
    sklearn_preds = sklearn_model.predict(X_test)
    sklearn_pred_time = time.perf_counter() - start_time
    
    # Calculate Sklearn Metrics
    sklearn_acc = accuracy_score(y_test, sklearn_preds)
    sklearn_prec = precision_score(y_test, sklearn_preds, average='macro')
    sklearn_rec = recall_score(y_test, sklearn_preds, average='macro')
    sklearn_f1 = f1_score(y_test, sklearn_preds, average='macro')
    
    print(f"Fit Time:        {sklearn_fit_time * 1000:.4f} ms")
    print(f"Predict Time:    {sklearn_pred_time * 1000:.4f} ms")
    print(f"Accuracy:        {sklearn_acc * 100:.2f}%")
    print(f"Precision (Macro): {sklearn_prec * 100:.2f}%")
    print(f"Recall (Macro):    {sklearn_rec * 100:.2f}%")
    print(f"F1-Score (Macro):  {sklearn_f1 * 100:.2f}%")
    print("-" * 60 + "\n")
    
    # Step 3: Benchmark Custom KNN Classifier
    print("--- Model 2: Custom KNN Classifier (NumPy from scratch) ---")
    custom_model = CustomKNNClassifier(n_neighbors=k, metric='euclidean')
    
    # Fit Benchmark (KNN is lazy, so this stores references)
    start_time = time.perf_counter()
    custom_model.fit(X_train, y_train)
    custom_fit_time = time.perf_counter() - start_time
    
    # Predict Benchmark (KNN does distance calculation on query)
    start_time = time.perf_counter()
    custom_preds = custom_model.predict(X_test)
    custom_pred_time = time.perf_counter() - start_time
    
    # Calculate Custom Metrics
    custom_acc = accuracy_score(y_test, custom_preds)
    custom_prec = precision_score(y_test, custom_preds, average='macro')
    custom_rec = recall_score(y_test, custom_preds, average='macro')
    custom_f1 = f1_score(y_test, custom_preds, average='macro')
    
    print(f"Fit Time:        {custom_fit_time * 1000:.4f} ms")
    print(f"Predict Time:    {custom_pred_time * 1000:.4f} ms")
    print(f"Accuracy:        {custom_acc * 100:.2f}%")
    print(f"Precision (Macro): {custom_prec * 100:.2f}%")
    print(f"Recall (Macro):    {custom_rec * 100:.2f}%")
    print(f"F1-Score (Macro):  {custom_f1 * 100:.2f}%")
    print("-" * 60 + "\n")
    
    # Step 4: Comparison & Validation Analysis
    print("--- Comparison Summary ---")
    preds_match = np.array_equal(sklearn_preds, custom_preds)
    mismatch_count = np.sum(sklearn_preds != custom_preds)
    
    print(f"Predictions Match Exactly? : {preds_match}")
    if not preds_match:
        print(f"Number of mismatched predictions: {mismatch_count} / {len(y_test)}")
        
    print(f"Accuracy Difference:       {abs(sklearn_acc - custom_acc) * 100:.2f}%")
    
    # Predict Speed Ratio
    speed_ratio = custom_pred_time / sklearn_pred_time if sklearn_pred_time > 0 else 1
    print(f"Scikit-learn Prediction Speed Factor: {speed_ratio:.2f}x faster than Custom implementation")
    
    # Display Confusion Matrix
    print("\nConfusion Matrix (Scikit-Learn Model):")
    print(confusion_matrix(y_test, sklearn_preds))
    print("\nConfusion Matrix (Custom Model):")
    print(confusion_matrix(y_test, custom_preds))
    print("=" * 60)

if __name__ == "__main__":
    # Import path setup for direct scripts running
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    run_pipeline(k=5)
