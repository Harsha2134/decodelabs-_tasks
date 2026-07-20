import pytest
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Add src folder to import path dynamically
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from data_utils import load_iris_data, preprocess_and_split
from custom_knn import CustomKNNClassifier

def test_load_iris_data():
    """
    Test that load_iris_data loads the dataset correctly,
    caches it to data/iris.csv, and returns a structured DataFrame.
    """
    df = load_iris_data()
    assert isinstance(df, pd.DataFrame), "Returned object must be a Pandas DataFrame"
    assert len(df) == 150, "Iris dataset must contain exactly 150 samples"
    
    # Check that required columns are present
    expected_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species", "species_name"]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"

def test_preprocess_and_split():
    """
    Test that preprocess_and_split splits the data into 80% train and 20% test sets,
    and applies standard scaling correctly.
    """
    df = load_iris_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_and_split(df, test_size=0.2, random_state=42)
    
    # Validate split sizes (150 * 0.8 = 120, 150 * 0.2 = 30)
    assert X_train.shape == (120, 4), f"Expected X_train shape (120, 4), got {X_train.shape}"
    assert X_test.shape == (30, 4), f"Expected X_test shape (30, 4), got {X_test.shape}"
    assert len(y_train) == 120, f"Expected y_train length 120, got {len(y_train)}"
    assert len(y_test) == 30, f"Expected y_test length 30, got {len(y_test)}"
    
    # Check scaling properties (Mean = 0, Std = 1 on training set)
    # Z-scores mean should be close to 0, standard deviation close to 1
    np.testing.assert_array_almost_equal(np.mean(X_train, axis=0), np.zeros(4), decimal=5)
    np.testing.assert_array_almost_equal(np.std(X_train, axis=0), np.ones(4), decimal=5)
    
    # Check that the scaler is returned and can transform new data
    assert isinstance(scaler, StandardScaler), "Returned scaler must be of type StandardScaler"

def test_custom_knn_logic():
    """
    Test that CustomKNNClassifier initializes, fits, and makes logical predictions on a mock dataset.
    """
    # 2D mock training data
    # Class 0: points near (0, 0)
    # Class 1: points near (10, 10)
    X_train = np.array([[0, 0], [0.5, 0.5], [1, 0], [10, 10], [9.5, 9.5], [10, 9]])
    y_train = np.array([0, 0, 0, 1, 1, 1])
    
    # Instantiate custom KNN
    knn = CustomKNNClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)
    
    # Query point close to Class 0
    query_0 = np.array([[0.2, 0.1]])
    pred_0 = knn.predict(query_0)
    assert pred_0[0] == 0, f"Expected prediction 0, got {pred_0[0]}"
    
    # Query point close to Class 1
    query_1 = np.array([[9.8, 9.2]])
    pred_1 = knn.predict(query_1)
    assert pred_1[0] == 1, f"Expected prediction 1, got {pred_1[0]}"

def test_custom_vs_sklearn_predictions():
    """
    Verify that the predictions of CustomKNNClassifier match scikit-learn's
    KNeighborsClassifier output on the Iris test split exactly.
    """
    df = load_iris_data()
    X_train, X_test, y_train, y_test, _ = preprocess_and_split(df, test_size=0.2, random_state=42)
    
    k = 5
    custom_model = CustomKNNClassifier(n_neighbors=k)
    sklearn_model = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    
    custom_model.fit(X_train, y_train)
    sklearn_model.fit(X_train, y_train)
    
    custom_preds = custom_model.predict(X_test)
    sklearn_preds = sklearn_model.predict(X_test)
    
    # Check if predictions are equal
    np.testing.assert_array_equal(custom_preds, sklearn_preds, 
                                  err_msg="Custom KNN predictions do not match Scikit-learn's predictions")
