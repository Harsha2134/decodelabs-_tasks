import numpy as np

class CustomKNNClassifier:
    """
    A custom implementation of the K-Nearest Neighbors Classifier using NumPy.
    
    This implementation conforms to the standard scikit-learn API with fit and predict methods,
    to facilitate direct comparison and integration.
    """
    
    def __init__(self, n_neighbors=5, metric='euclidean'):
        """
        Initialize the custom KNN Classifier.
        
        Args:
            n_neighbors (int): Number of neighbors to use for majority voting. Default is 5.
            metric (str): Distance metric to use. Currently supports 'euclidean'.
        """
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.X_train = None
        self.y_train = None
        
    def fit(self, X, y):
        """
        Fit the model using X as training data and y as target values.
        Since KNN is a lazy learner, fitting simply stores the training data.
        
        Args:
            X (array-like): Training data features of shape (n_samples, n_features).
            y (array-like): Training labels of shape (n_samples,).
        """
        # Convert inputs to NumPy arrays for efficient array operations
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self
        
    def _calculate_distances(self, x_query):
        """
        Calculate distance between a query point and all training points.
        
        Args:
            x_query (ndarray): A single data point of shape (n_features,).
            
        Returns:
            distances (ndarray): Distance to each point in X_train of shape (n_samples,).
        """
        if self.metric == 'euclidean':
            # Euclidean distance formula: sqrt(sum((x1 - x2)^2))
            return np.sqrt(np.sum((self.X_train - x_query) ** 2, axis=1))
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")
            
    def predict_single(self, x_query):
        """
        Predict the class label for a single query point.
        
        Args:
            x_query (ndarray): A single data point of shape (n_features,).
            
        Returns:
            prediction (int/str): The predicted class label.
        """
        # 1. Compute distances to all training samples
        distances = self._calculate_distances(x_query)
        
        # 2. Get the indices of the k smallest distances
        # np.argsort returns indices that would sort the array
        k_indices = np.argsort(distances)[:self.n_neighbors]
        
        # 3. Extract the labels of the k nearest neighbors
        k_nearest_labels = self.y_train[k_indices]
        
        # 4. Perform a majority vote
        # count the occurrences of each class label
        unique_classes, counts = np.unique(k_nearest_labels, return_counts=True)
        
        # 5. Return the class with the maximum vote
        majority_index = np.argmax(counts)
        return unique_classes[majority_index]
        
    def predict(self, X):
        """
        Predict class labels for the input dataset X.
        
        Args:
            X (array-like): Test features of shape (n_query_samples, n_features).
            
        Returns:
            predictions (ndarray): Predicted class labels of shape (n_query_samples,).
        """
        X_query = np.array(X)
        # Apply the prediction function to every row in X_query
        predictions = [self.predict_single(x) for x in X_query]
        return np.array(predictions)

    def get_params(self, deep=True):
        """
        Get parameters for this estimator (required for compatibility with sklearn helpers).
        """
        return {"n_neighbors": self.n_neighbors, "metric": self.metric}
