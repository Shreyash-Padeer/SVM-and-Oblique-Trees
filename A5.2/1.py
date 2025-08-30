import numpy as np
from sklearn.linear_model import LogisticRegression

class ObliqueDecisionTree:
    def __init__(self, max_depth, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        num_samples, num_features = X.shape

        # Check stopping conditions
        if num_samples < self.min_samples_split or depth == self.max_depth:
            return np.mean(y)  # Leaf node

        # Fit logistic regression to find the best linear combination of features
        model = LogisticRegression()
        model.fit(X, y)

        # Calculate predicted probabilities
        predictions = model.predict_proba(X)[:, 1]  # Probability of class 1
        best_gini = float('inf')
        best_threshold = None

        # Evaluate thresholds to minimize Gini impurity
        for threshold in np.unique(predictions):
            left_indices = predictions < threshold
            right_indices = predictions >= threshold

            gini = self._gini_impurity(y[left_indices], y[right_indices])

            if gini < best_gini:
                best_gini = gini
                best_threshold = threshold
                best_coef = model.coef_

        # Recursively build the left and right subtrees
        left_tree = self._build_tree(X[predictions < best_threshold], y[predictions < best_threshold], depth + 1)
        right_tree = self._build_tree(X[predictions >= best_threshold], y[predictions >= best_threshold], depth + 1)

        return (best_coef, best_threshold, left_tree, right_tree)

    def _gini_impurity(self, left_y, right_y):
        total_samples = len(left_y) + len(right_y)
        if total_samples == 0:
            return 0
        left_prob = len(left_y) / total_samples
        right_prob = len(right_y) / total_samples

        left_gini = 1 - sum((np.sum(left_y == c) / len(left_y)) ** 2 for c in np.unique(left_y)) if len(left_y) > 0 else 0
        right_gini = 1 - sum((np.sum(right_y == c) / len(right_y)) ** 2 for c in np.unique(right_y)) if len(right_y) > 0 else 0

        return left_prob * left_gini + right_prob * right_gini

    def predict(self, X):
        return np.array([self._predict_single(x, self.tree) for x in X])

    def _predict_single(self, x, tree):
        if isinstance(tree, tuple):
            coef, threshold, left_tree, right_tree = tree
            prediction = np.dot(coef, x) >= threshold
            return self._predict_single(x, left_tree if prediction else right_tree)
        else:
            return tree  # Leaf node prediction

# Example usage:
if __name__ == "__main__":
    import pandas as pd

    # Load your dataset here
    data = pd.read_csv('train_sample.csv',header=None)
    print(f'count = {len(data)}')

    # X = data.drop('target', axis=1).values  # Replace 'target' with your target column name
    # y = data['target'].values  # Replace 'target' with your target column name
    
    X = data[:-1].values  # Replace 'target' with your target column name
    y = data[-1:].values  # Replace 'target' with your target column name

    # Create and train the oblique decision tree
    tree = ObliqueDecisionTree(max_depth=5)  # You may need to adjust max_depth
    tree.fit(X, y)

    # Make predictions
    predictions = tree.predict(X)
    print("Predictions:", predictions)
