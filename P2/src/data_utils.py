import os
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_iris_data(filepath="data/iris.csv"):
    """
    Loads the Iris dataset. If a local CSV cache exists at 'filepath', it reads from it.
    Otherwise, it loads the dataset from scikit-learn, constructs a structured DataFrame,
    caches it to 'filepath', and returns it.
    
    Args:
        filepath (str): Local path to read/write the Iris dataset CSV.
        
    Returns:
        df (pd.DataFrame): The Iris dataset DataFrame.
    """
    # Normalize path to work across Windows and UNIX environments
    filepath = os.path.abspath(filepath)
    
    if os.path.exists(filepath):
        print(f"Loading Iris dataset from local cache: {filepath}")
        return pd.read_csv(filepath)
    
    print("Local cache not found. Fetching Iris dataset from scikit-learn...")
    # Create target directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Load from sklearn
    iris_bunch = load_iris()
    
    # Construct DataFrame
    # Feature columns: sepal length, sepal width, petal length, petal width
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df = pd.DataFrame(iris_bunch.data, columns=feature_names)
    
    # Append labels
    df["species"] = iris_bunch.target
    
    # Map target numbers (0, 1, 2) to class names ('setosa', 'versicolor', 'virginica')
    species_map = {i: name for i, name in enumerate(iris_bunch.target_names)}
    df["species_name"] = df["species"].map(species_map)
    
    # Cache to CSV
    df.to_csv(filepath, index=False)
    print(f"Dataset cached successfully to: {filepath}")
    
    return df

def preprocess_and_split(df, test_size=0.2, random_state=42):
    """
    Preprocess the Iris DataFrame:
    1. Extract feature values (X) and class labels (y).
    2. Shuffle and split into training (80%) and test (20%) sets.
    3. Scale features using standard standardization (Mean = 0, Variance = 1).
    
    Args:
        df (pd.DataFrame): Input Iris DataFrame.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Seed for shuffling reproducibility.
        
    Returns:
        X_train_scaled (ndarray): Standardized training features.
        X_test_scaled (ndarray): Standardized testing features.
        y_train (ndarray): Training labels.
        y_test (ndarray): Testing labels.
        scaler (StandardScaler): Fitted scaler object for future scaling.
    """
    # Features and labels extraction
    feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    X = df[feature_cols].values
    y = df["species"].values
    
    # Perform stratified split to maintain class balance in both train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    # Fit the scaler on training data and transform both train and test sets
    # This prevents data leakage from the test set
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
