
import pandas as pd
import numpy as np
import pickle

# 1. Load dataset
df = pd.read_csv("student-mat.csv", sep=";")

print("Dataset loaded:", df.shape)

# 2. Select input features
features = [
    "age", "sex", "studytime", "failures",
    "absences", "Medu", "Fedu",
    "schoolsup", "higher", "internet",
    "G1", "G2"
]

X = df[features].copy()
y = df["G3"].to_numpy(dtype=float)

# 3. Encode categorical features
X = pd.get_dummies(X, drop_first=True, dtype=float)
X = X.fillna(X.median())

# 4. Split training and testing data
np.random.seed(42)
indices = np.random.permutation(len(X))

split = int(0.8 * len(X))
train_idx = indices[:split]
test_idx = indices[split:]

X_train = X.iloc[train_idx].to_numpy(dtype=float)
X_test = X.iloc[test_idx].to_numpy(dtype=float)

y_train = y[train_idx]
y_test = y[test_idx]

# 5. Standardise features
means = X_train.mean(axis=0)
stds = X_train.std(axis=0)
stds[stds == 0] = 1

X_train_scaled = (X_train - means) / stds
X_test_scaled = (X_test - means) / stds

# 6. Add intercept column
X_train_final = np.column_stack(
    [np.ones(len(X_train_scaled)), X_train_scaled]
)

X_test_final = np.column_stack(
    [np.ones(len(X_test_scaled)), X_test_scaled]
)

# 7. Train Linear Regression using NumPy
coefficients = np.linalg.lstsq(
    X_train_final, y_train, rcond=None
)[0]

print("\nModel training completed!")

# 8. Predict test results
predictions = X_test_final @ coefficients

# 9. Evaluate model
mae = np.mean(np.abs(y_test - predictions))
rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

ss_res = np.sum((y_test - predictions) ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_total)

print("\nMODEL EVALUATION")
print("------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# 10. Save trained model
model_data = {
    "features": features,
    "columns": X.columns.tolist(),
    "means": means,
    "stds": stds,
    "coefficients": coefficients
}

with open("student_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

print("\nModel saved successfully!")
print("File: student_model.pkl")
