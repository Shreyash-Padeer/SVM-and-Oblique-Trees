import json
import numpy as np

def load_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def compare_weights(file1, file2, tolerance=1e-6):
    # Load the JSON data
    data1 = load_json(file1)
    data2 = load_json(file2)
    
    # Check if both files have the same number of entries in weights
    weights1 = np.array(data1['weights'])
    weights2 = np.array(data2['weights'])
    bias1 = data1['bias']
    bias2 = data2['bias']
    
    if len(weights1) != len(weights2):
        print("Mismatch in number of entries in weights.")
        return False
    
    # Calculate relative error for each weight and check if within tolerance
    relative_errors = np.abs(weights1 - weights2)
    if np.all(relative_errors < tolerance) and np.abs(bias1 - bias2) < tolerance:
        print("Files match within the specified tolerance.")
        return True
    else:
        print("Files do not match within the specified tolerance.")
        return False

# Example usage
file1 = "weight_train_nls.json"       # Path to the output JSON file
file2 = "COL774_A5_SVM//weights_nls.json" # Path to the sample correct JSON file
compare_weights(file1, file2)