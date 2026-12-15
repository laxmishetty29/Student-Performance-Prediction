
import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("student-mat.csv", sep=";")

# 2. Select features and target
features = [
    "age", "sex", "studytime", "failures",
    "absences", "Medu", "Fedu",
    "schoolsup", "higher", "internet",
    "G1", "G2"
]

X = pd.get_dummies(df[features], drop_first=True, dtype=float)
y = df["G3"].to_numpy(dtype=float)

# 3. Evaluate using five different splits
results = []

for seed in [10, 20, 30, 40, 50]:

    np.random.seed(seed)
    indices = np.random.permutation(len(X))

    split = int(0.8 * len(X))
    train_idx = indices[:split]
    test_idx = indices[split:]

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y[train_idx]
    y_test = y[test_idx]

    # Handle missing values using training data only
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    # Standardise using training data only
    means = X_train.mean()
    stds = X_train.std().replace(0, 1)

    X_train_scaled = (X_train - means) / stds
    X_test_scaled = (X_test - means) / stds

    # Add intercept
    X_train_final = np.column_stack([
        np.ones(len(X_train_scaled)),
        X_train_scaled.to_numpy()
    ])

    X_test_final = np.column_stack([
        np.ones(len(X_test_scaled)),
        X_test_scaled.to_numpy()
    ])

    # Train Linear Regression
    coefficients = np.linalg.lstsq(
        X_train_final, y_train, rcond=None
    )[0]

    # Predict
    predictions = X_test_final @ coefficients

    # Evaluate
    mae = np.mean(np.abs(y_test - predictions))
    rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

    ss_res = np.sum((y_test - predictions) ** 2)
    ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_total

    results.append([mae, rmse, r2])

    print(f"\nSplit {seed}:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.2f}")

# 4. Average results
results = np.array(results)

print("\n========== AVERAGE RESULTS ==========")
print("Average MAE:", round(results[:, 0].mean(), 2))
print("Average RMSE:", round(results[:, 1].mean(), 2))
print("Average R2:", round(results[:, 2].mean(), 2))
