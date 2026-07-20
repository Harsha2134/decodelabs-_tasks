import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_utils import load_iris_data

def run_imbalance_demonstration():
    """
    Demonstrates the 'Accuracy Mirage' using an artificially imbalanced Iris dataset:
    - Retains 100% of Virginica samples (50).
    - Downsamples Setosa to 10% (5 samples).
    - Downsamples Versicolor to 10% (5 samples).
    - Trains a KNN classifier and evaluates metrics.
    - Compares a Dummy Majority Classifier to highlight the hazard of relying only on accuracy.
    """
    print("=" * 70)
    print("DIAGNOSTIC DEMONSTRATION: THE ACCURACY MIRAGE IN IMBALANCED DATA")
    print("=" * 70)
    
    # 1. Load balanced dataset
    df = load_iris_data()
    
    print("Original balanced dataset class distribution:")
    print(df["species_name"].value_counts().to_string())
    print("-" * 70)
    
    # 2. Artificially construct an imbalanced dataset
    # Filter classes
    setosa_df = df[df["species_name"] == "setosa"]
    versicolor_df = df[df["species_name"] == "versicolor"]
    virginica_df = df[df["species_name"] == "virginica"]
    
    # Downsample Setosa and Versicolor to 5 samples each
    setosa_imbalanced = setosa_df.sample(n=5, random_state=42)
    versicolor_imbalanced = versicolor_df.sample(n=5, random_state=42)
    
    # Concatenate to create imbalanced DataFrame (60 samples total: 5 Setosa, 5 Versicolor, 50 Virginica)
    df_imbalanced = pd.concat([setosa_imbalanced, versicolor_imbalanced, virginica_df])
    
    print("Artificially imbalanced dataset class distribution (Virginica is 83.3%):")
    print(df_imbalanced["species_name"].value_counts().to_string())
    print(f"Total samples: {len(df_imbalanced)}\n")
    print("-" * 70)
    
    # 3. Preprocess and split the imbalanced dataset
    X_imb = df_imbalanced[["sepal_length", "sepal_width", "petal_length", "petal_width"]].values
    y_imb = df_imbalanced["species"].values
    
    # Shuffle and split (70% train, 30% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_imb, y_imb, test_size=0.3, random_state=42, stratify=y_imb
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train KNN on Imbalanced Data
    knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    knn_preds = knn.predict(X_test_scaled)
    
    # 5. Create a Dummy Majority-Class Classifier (Always predicts 2/Virginica)
    # The dummy predictions are all 2s
    dummy_preds = np.full_like(y_test, fill_value=2)
    
    # 6. Evaluation Metric Comparison
    knn_acc = accuracy_score(y_test, knn_preds)
    knn_prec = precision_score(y_test, knn_preds, average='macro', zero_division=0)
    knn_rec = recall_score(y_test, knn_preds, average='macro', zero_division=0)
    knn_f1 = f1_score(y_test, knn_preds, average='macro', zero_division=0)
    
    dummy_acc = accuracy_score(y_test, dummy_preds)
    dummy_prec = precision_score(y_test, dummy_preds, average='macro', zero_division=0)
    dummy_rec = recall_score(y_test, dummy_preds, average='macro', zero_division=0)
    dummy_f1 = f1_score(y_test, dummy_preds, average='macro', zero_division=0)
    
    # 7. Print Results Table
    results = pd.DataFrame({
        "Metric": ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"],
        "KNN Classifier": [f"{knn_acc*100:.1f}%", f"{knn_prec*100:.1f}%", f"{knn_rec*100:.1f}%", f"{knn_f1*100:.1f}%"],
        "Dummy Classifier (Always Virginica)": [f"{dummy_acc*100:.1f}%", f"{dummy_prec*100:.1f}%", f"{dummy_rec*100:.1f}%", f"{dummy_f1*100:.1f}%"]
    })
    
    print("COMPARATIVE EVALUATION ON TEST SET (18 samples total):")
    print(results.to_string(index=False))
    print("\n" + "-" * 70)
    
    # 8. Confusion Matrices
    print("Confusion Matrix - KNN Classifier:")
    print(confusion_matrix(y_test, knn_preds))
    print("\nConfusion Matrix - Dummy Classifier:")
    print(confusion_matrix(y_test, dummy_preds))
    print("-" * 70)
    
    # 9. Educational Explanation
    explanation = """
=== CORE LESSONS & CONCEPT EXPLANATIONS ===

1. What is the 'Accuracy Mirage'?
   In highly imbalanced datasets, accuracy is a highly deceptive metric. Here, the dummy classifier 
   simply predicts the majority class ("Virginica", index 2) for every sample. Since 83.3% of the 
   dataset consists of Virginica, this simple rule achieves 83.3% accuracy!
   
   If we only looked at accuracy, we might conclude the Dummy Classifier is a decent model. 
   However, it completely fails to classify Setosa (class 0) and Versicolor (class 1).

2. Why are Precision, Recall, and F1-Score important?
   - Precision: Measures the ratio of true positives to total predicted positives (TP / (TP + FP)).
     For the Dummy model, precision drops to 27.8% (macro average) because of massive false positives 
     on the minority classes.
   - Recall: Measures the ratio of true positives to total actual positives (TP / (TP + FN)).
     For the Dummy model, recall is only 33.3% because it misses 100% of Setosa and Versicolor.
   - F1-Score: The harmonic mean of Precision and Recall. It acts as a balanced metric that penalizes 
     extreme imbalances. The Dummy Classifier's macro F1-score is only 30.3%, exposing its uselessness.

3. Standard Scaling Role in KNN:
   Standard scaling is crucial for distance-based algorithms like KNN. If features have vastly 
   different scales (e.g., scale 0-1 vs. 0-1000), features with larger magnitudes will dominate 
   the Euclidean distance calculation, rendering the other features irrelevant.
"""
    print(explanation)
    print("=" * 70)

if __name__ == "__main__":
    # Import path setup for direct execution
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    run_imbalance_demonstration()
