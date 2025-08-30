import sys
import numpy as np
import pandas as pd
from logistic_regression import logistic_regression

class ObliqueDecisionTree:
    def __init__(self, max_depth, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    
    def gini_impurity(self, y):
        counts = np.bincount(y)
        probabilities = counts / len(y)
        return 1 - np.sum(probabilities ** 2)
    
    def fit(self, X, y):
        self.tree = self.build_tree(X, y, depth=0)

    def build_tree(self, features, labels, depth=0):
        if depth >= self.max_depth or len(labels) < self.min_samples_split or np.all(labels == labels[0]):
            leaf_value = np.bincount(labels).argmax()
            return {'type': 'leaf', 'class': leaf_value}

        weights, thrsh, split = self.best_split(features, labels)
        if split is None:
            leaf_value = np.bincount(labels).argmax()
            return {'type': 'leaf', 'class': leaf_value}

        left_mask, right_mask = split

        left_node = self.build_tree(features[left_mask], labels[left_mask], depth + 1)
        right_node = self.build_tree(features[right_mask], labels[right_mask], depth + 1)

        return {
            'type': 'node',
            'weights': weights,
            'threshold': thrsh,
            'left': left_node,
            'right': right_node,
            'majority_class': np.bincount(labels).argmax()
        }
    
    def best_split(self, features, labels):
        weights = logistic_regression(features, labels)
        predictions = np.dot(features, weights)
        predictions_sort = np.sort(predictions)

        best_val = float('inf')
        best_threshold, best_split = None, None

        for i in range(1, len(predictions_sort)):
            thre = (predictions_sort[i - 1] + predictions_sort[i]) / 2
            left_tree_mask = predictions <= thre
            right_tree_mask = predictions > thre
            left_label = labels[left_tree_mask]
            right_label = labels[right_tree_mask]
            if (len(left_label)==0) or (len(right_label)==0):
                continue
            impurity_left = self.gini_impurity(left_label)
            impurity_right = self.gini_impurity(right_label)
            weighted_val = (len(left_label) * impurity_left + len(right_label) * impurity_right) / len(labels)

            if weighted_val < best_val:
                best_val, best_threshold, best_split = weighted_val, thre, (left_tree_mask, right_tree_mask)
        return weights, best_threshold, best_split
    def should_prune(self, node, X_val, y_val):
        y_pred_full = self.predict(X_val)
        full_accuracy = np.mean(y_pred_full == y_val)

        majority_class = np.bincount(y_val).argmax()
        original_node = node.copy()
        node['type'] = 'leaf'
        node['class'] = majority_class
        node.pop('left', None)
        node.pop('right', None)


        y_pred_pruned = self.predict(X_val)
        pruned_accuracy = np.mean(y_pred_pruned == y_val)

        if pruned_accuracy < full_accuracy:
            node.update(original_node)
            return False 
        else:
            return True 

    def prune_node(self, node, X_val, y_val):
        if node['type'] == 'leaf':
            return
        
        if(len(y_val)==0):
            node['type'] = 'leaf'
            node['class'] = 0
            return

        threshold = node['threshold']
        weights = node['weights']
        predictions = np.dot(X_val, weights)
        left_tree_mask = predictions <= threshold
        right_tree_mask = predictions > threshold


        self.prune_node(node['left'], X_val[left_tree_mask], y_val[left_tree_mask])
        self.prune_node(node['right'], X_val[right_tree_mask], y_val[right_tree_mask])

        if self.should_prune(node, X_val, y_val):
            return 
        return 
    def predict(self, X):
        def predict_sample(x, node):
            if node['type'] == 'leaf':
                return node['class']
            if np.dot(x, node['weights']) <= node['threshold']:
                return predict_sample(x, node['left'])
            else:
                return predict_sample(x, node['right'])
        return np.array([predict_sample(x, self.tree) for x in X])

    def save_tree_parameters(self, node,file_path ,node_id=1):

        data = []
        def traverse_and_collect(node, node_id):
            if node['type'] == 'leaf':
                return
            weights, threshold = node['weights'], node['threshold']
            data.append([node_id] + list(weights) + [threshold])
            traverse_and_collect(node['left'], node_id * 2)
            traverse_and_collect(node['right'], node_id * 2 + 1)
        traverse_and_collect(node, node_id)

        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False,header= None)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Insufficient arguments provided.")
        sys.exit(1)

    mode = sys.argv[1]
    
    if mode == "train":
        if sys.argv[2] == "unpruned":
            train_file = sys.argv[3]
            depth = int(sys.argv[4])
            weight_file = sys.argv[5]

            real_data = pd.read_csv(train_file)
            real_features = real_data.iloc[:,:-1].values
            real_labels = real_data.iloc[:,-1].values.astype(int)
            realTree = ObliqueDecisionTree(max_depth=depth)
            realTree.fit(real_features, real_labels)
            realTree.save_tree_parameters(realTree.tree,weight_file)
        
        elif sys.argv[2] == "pruned":
            train_file = sys.argv[3]
            val_file = sys.argv[4]
            depth = int(sys.argv[5])
            weight_file = sys.argv[6]

            real_data = pd.read_csv(train_file)
            real_features = real_data.iloc[:,:-1].values
            real_labels = real_data.iloc[:,-1].values.astype(int)

            real_val_data = pd.read_csv(val_file)
            real_val_features = real_val_data.iloc[:,:-1].values
            real_val_labels = real_val_data.iloc[:,-1].values.astype(int)

            realTree = ObliqueDecisionTree(max_depth=depth)
            realTree.fit(real_features, real_labels)
            realTree.prune_node(realTree.tree,real_val_features,real_val_labels)
            realTree.save_tree_parameters(realTree.tree,weight_file)

    elif mode == "test" and len(sys.argv) == 7:
        train_file = sys.argv[2]
        val_file = sys.argv[3]
        test_file = sys.argv[4]
        depth = int(sys.argv[5])
        prediction_file = sys.argv[6]

        real_data = pd.read_csv(train_file)
        real_features = real_data.iloc[:,:-1].values
        real_labels = real_data.iloc[:,-1].values.astype(int)

        real_val_data = pd.read_csv(val_file)
        real_val_features = real_val_data.iloc[:,:-1].values
        real_val_labels = real_val_data.iloc[:,-1].values.astype(int)

        real_test_data = pd.read_csv(test_file)
        real_test_features = real_test_data.iloc[:,:-1].values

        realTree = ObliqueDecisionTree(max_depth=depth)
        realTree.fit(real_features, real_labels)
        realTree.save_tree_parameters(realTree.tree,"weights_real_unpruned.csv")
        realTree.prune_node(realTree.tree,real_val_features,real_val_labels)
        realTree.save_tree_parameters(realTree.tree,"weights_real_pruned.csv")
        test_pred = realTree.predict(real_test_features)
        np.savetxt(prediction_file, test_pred, delimiter=",", fmt="%d")
    