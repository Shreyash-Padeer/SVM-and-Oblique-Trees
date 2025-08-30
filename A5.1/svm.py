import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import cvxpy as cp
import json

def preprocess_labels(y):
    return np.where(y == 0, -1, 1)

def load_data(file_path):
    df = pd.read_csv(file_path)
    X = df.iloc[:, :-1].values  # Features
    y = df.iloc[:, -1].values    # Labels

    scaler = StandardScaler()
    X = scaler.fit_transform(X)  # Normalize features

    y = preprocess_labels(y)
    
    return X, y

def svm_l1(X, y, C=1):
    n, m = X.shape  # n = number of samples, m = number of features
    w = cp.Variable(m)  # Weight vector
    b = cp.Variable()    # Bias term
    xi = cp.Variable(n)  # Slack variables

    # Objective function
    objective = cp.Minimize(0.5 * cp.norm(w, 1) + C * cp.sum(xi))

    # Constraints
    constraints = [y[i] * (X[i] @ w + b) >= 1 - xi[i] for i in range(n)]
    constraints += [xi >= 0]

    # Problem definition
    problem = cp.Problem(objective, constraints)
    problem.solve()

    return w.value, b.value, xi.value

def find_support_vectors(X, y, w, b, xi, tolerance=1e-4):
    support_vectors = []
    for i in range(len(y)):
        # Check if xi[i] is close to zero within the tolerance
        if xi[i] > tolerance:
            support_vectors.clear()
            break
        # Check if the point is within the margin boundary (support vector condition)
        if np.abs(y[i] * (X[i] @ w + b) - 1) <= tolerance:
            support_vectors.append(i)
    
    # Determine if the dataset is linearly separable based on the absence of slack
    separable = int(np.all(xi <= tolerance))  # 1 if linearly separable, else 0
    return separable, support_vectors

def save_results(weights, bias, separable, support_vectors, output_prefix):
    weight_output = {
        "weights": weights.tolist(),
        "bias": float(bias)
    }
    
    sv_output = {
        "seperable": separable,
        "support_vectors": support_vectors
    }
    
    with open(f"weight_{output_prefix}.json", "w") as f:
        json.dump(weight_output, f, indent=2)

    with open(f"sv_{output_prefix}.json", "w") as f:
        json.dump(sv_output, f, indent=2)

def main(file_path):
    X, y = load_data(file_path)
    w, b, xi = svm_l1(X, y)
    separable, support_vectors = find_support_vectors(X, y, w, b, xi)
    
    # Generate a unique output prefix from the filename
    output_prefix = file_path.split('.')[0].split('/')[-1].split('_')[-1]
    save_results(w, b, separable, support_vectors, output_prefix)

if __name__ == "__main__":
    import sys
    main(sys.argv[1])
