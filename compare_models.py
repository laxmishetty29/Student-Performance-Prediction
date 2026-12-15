
import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("student-mat.csv", sep=";")

features = [
    "age", "sex", "studytime", "failures",
    "absences", "Medu", "Fedu",
    "schoolsup", "higher", "internet",
    "G1", "G2"
]

X = pd.get_dummies(df[features], drop_first=True, dtype=float)
y = df["G3"].to_numpy(dtype=float)

# 2. Train-test split
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()
y_train = y[train_idx]
y_test = y[test_idx]

# 3. Handle missing values
medians = X_train.median()
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# 4. Linear Regression
means = X_train.mean()
stds = X_train.std().replace(0, 1)

X_train_scaled = (X_train - means) / stds
X_test_scaled = (X_test - means) / stds

A_train = np.column_stack([
    np.ones(len(X_train_scaled)),
    X_train_scaled.to_numpy()
])

A_test = np.column_stack([
    np.ones(len(X_test_scaled)),
    X_test_scaled.to_numpy()
])

coefficients = np.linalg.lstsq(
    A_train, y_train, rcond=None
)[0]

linear_predictions = A_test @ coefficients


# 5. Decision Tree Regression (pure Python)
def build_tree(X, y, depth=0, max_depth=4, min_leaf=8):

    node = {"value": float(np.mean(y))}

    if depth >= max_depth or len(y) < 2 * min_leaf:
        return node

    best_error = np.inf
    best_split = None

    for feature in range(X.shape[1]):

        values = np.unique(X[:, feature])

        if len(values) < 2:
            continue

        thresholds = (values[:-1] + values[1:]) / 2

        for threshold in thresholds:

            left_mask = X[:, feature] <= threshold
            right_mask = ~left_mask

            if (left_mask.sum() < min_leaf or
                    right_mask.sum() < min_leaf):
                continue

            left_y = y[left_mask]
            right_y = y[right_mask]

            error = (
                np.sum((left_y - left_y.mean()) ** 2) +
                np.sum((right_y - right_y.mean()) ** 2)
            )

            if error < best_error:
                best_error = error
                best_split = (feature, threshold)

    if best_split is None:
        return node

    feature, threshold = best_split
    left_mask = X[:, feature] <= threshold

    node["feature"] = feature
    node["threshold"] = float(threshold)

    node["left"] = build_tree(
        X[left_mask], y[left_mask],
        depth + 1, max_depth, min_leaf
    )

    node["right"] = build_tree(
        X[~left_mask], y[~left_mask],
        depth + 1, max_depth, min_leaf
    )

    return node


def predict_tree(tree, row):

    if "feature" not in tree:
        return tree["value"]

    if row[tree["feature"]] <= tree["threshold"]:
        return predict_tree(tree["left"], row)

    return predict_tree(tree["right"], row)


X_train_array = X_train.to_numpy()
X_test_array = X_test.to_numpy()

tree = build_tree(X_train_array, y_train)

tree_predictions = np.array([
    predict_tree(tree, row) for row in X_test_array
])


# 6. Evaluation function
def evaluate(name, actual, predicted):

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    ss_res = np.sum((actual - predicted) ** 2)
    ss_total = np.sum((actual - actual.mean()) ** 2)
    r2 = 1 - ss_res / ss_total

    print(f"\n{name}")
    print("-" * 35)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

    return mae, rmse, r2


print("\nMACHINE LEARNING MODEL COMPARISON")

linear_results = evaluate(
    "Linear Regression", y_test, linear_predictions
)

tree_results = evaluate(
    "Decision Tree Regression", y_test, tree_predictions
)

print("\nCOMPARISON COMPLETED!")
