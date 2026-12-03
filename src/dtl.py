import numpy as np
import json 

def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return (1 - np.sum(p**2))

def gini_rows(counts):
    total = counts.sum(axis=1, keepdims=True)
    p = counts/total
    return 1 - np.sum(p**2, axis=1) 

def left_right_counts(x, y):
    order = np.argsort(x) 
    x_sorted = x[order]
    y_sorted = y[order]

    left_safe = np.cumsum(y_sorted == 0)
    left_phishing = np.cumsum(y_sorted == 1)
    left = np.stack([left_safe, left_phishing], axis = 1)

    total = left[-1]
    right = total - left

    left = left[:-1]
    right = right[:-1]
    thresholds = (x_sorted[:-1] + x_sorted[1:]) / 2
    return thresholds, left, right

def best_split_column(x, y):
    if len(x) < 2:
        return None
    thresholds, left, right = left_right_counts(x, y)
    n = len(x)

    n_left = left.sum(axis=1)
    n_right = right.sum(axis=1)
    weighted_gini = (n_left * gini_rows(left) + n_right * gini_rows(right)) / n

    x_sort = np.sort(x)
    valid = x_sort[:-1] != x_sort[1:]
    if not valid.any():
        return None

    weighted_gini = np.where(valid, weighted_gini, np.inf)
    i = np.argmin(weighted_gini)
    return weighted_gini[i], thresholds[i]


def split_score(left_mask, y):
    left = np.bincount(y[left_mask], minlength=2)
    right = np.bincount(y[~left_mask], minlength=2)
    return (left.sum() * gini(left) + right.sum() * gini(right)) / len(y)


def find_best_split(X, y):
    best = None
    for j in range(X.shape[1]):
        col = X[:, j]
        present = ~np.isnan(col)
        result = best_split_column(col[present], y[present])
        if result is None:
            continue
        _, threshold = result

        left_present = col[present] <= threshold
        null_left = bool(left_present.sum() >= (~left_present).sum()) 

        left_mask = np.where(present, col <= threshold, null_left)
        score = split_score(left_mask, y)

        if best is None or score < best[0]:
            best = (score, j, threshold, null_left)
    return best

class Node:
    def __init__(self, counts, feature=None, threshold=None, left=None, right=None, null_left=True):
        self.counts = counts
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.null_left = null_left

    def is_leaf(self):
        return self.left is None

def node_to_dict(node):
    data = {"counts": [int(c) for c in node.counts]}
    if node.is_leaf():
        return data
    data["feature"] = int(node.feature)
    data["threshold"] = float(node.threshold)
    data["null_left"] = bool(node.null_left)
    data["left"] = node_to_dict(node.left)
    data["right"] = node_to_dict(node.right)
    return data

def dict_to_node(data):
    counts = np.array(data["counts"], dtype=int)
    if "left" not in data:
        return Node(counts)
    left = dict_to_node(data["left"])
    right = dict_to_node(data["right"])
    return Node(counts, data["feature"], data["threshold"], left, right, data["null_left"])


def node_error(node, total):
    return node.counts.sum() / total * gini(node.counts)


def leaf_stats(node, total):
    if node.is_leaf():
        return node_error(node, total), 1
    left_error, left_leaves = leaf_stats(node.left, total)
    right_error, right_leaves = leaf_stats(node.right, total)
    return left_error + right_error, left_leaves + right_leaves


def weakest_link(node, total):
    if node.is_leaf():
        return None, np.inf
    error, leaves = leaf_stats(node, total)
    best_node = node
    best_alpha = (node_error(node, total) - error) / (leaves - 1)
    for child in (node.left, node.right):
        child_node, child_alpha = weakest_link(child, total)
        if child_alpha < best_alpha:
            best_node, best_alpha = child_node, child_alpha
    return best_node, best_alpha


def cut(node):
    node.left = None
    node.right = None
    node.feature = None
    node.threshold = None


def pruning_path(root):
    tree = dict_to_node(node_to_dict(root))
    total = tree.counts.sum()
    alphas = [0.0]
    while not tree.is_leaf():
        node, alpha = weakest_link(tree, total)
        alphas.append(max(alpha, alphas[-1]))
        cut(node)
    return alphas


def prune(root, alpha):
    tree = dict_to_node(node_to_dict(root))
    total = tree.counts.sum()
    while not tree.is_leaf():
        node, weakest = weakest_link(tree, total)
        if weakest > alpha:
            break
        cut(node)
    return tree


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2, min_gain=0.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.root = self.build(X, y, depth=0)
        return self

    def build(self, X, y, depth):
        counts = np.bincount(y, minlength=2)

        if (counts == 0).any() or depth >= self.max_depth or len(y) < self.min_samples_split:
            return Node(counts)

        result = find_best_split(X, y)
        if result is None:
            return Node(counts)
        score, j, threshold, null_left = result

        gain = gini(counts) - score
        if gain < self.min_gain:
            return Node(counts)

        col = X[:, j]
        present = ~np.isnan(col)
        left_mask = np.where(present, col <= threshold, null_left)

        left = self.build(X[left_mask], y[left_mask], depth + 1)
        right = self.build(X[~left_mask], y[~left_mask], depth + 1)

        return Node(counts, j, threshold, left, right, null_left)

    def descend(self, x):
        node = self.root
        while not node.is_leaf():
            value = x[node.feature]
            if np.isnan(value):
                go_left = node.null_left
            else:
                go_left = value <= node.threshold
            node = node.left if go_left else node.right
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([np.argmax(self.descend(x).counts) for x in X])

    def predict_probability(self, X):
        X = np.asarray(X, dtype=float)
        probabilities = []
        for x in X:
            counts = self.descend(x).counts
            probabilities.append(counts / counts.sum())
        return np.array(probabilities)

    def save(self, path):
        data = {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_gain": self.min_gain,
            "root": node_to_dict(self.root),
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        model = cls(data["max_depth"], data["min_samples_split"], data["min_gain"])
        model.root = dict_to_node(data["root"])
        return model