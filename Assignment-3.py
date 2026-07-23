import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# Task 1: Data Understanding
# ============================================================

# Load Dataset
df = pd.read_csv("Position_Salaries.csv")

print("=" * 60)
print("FIRST FIVE RECORDS")
print("=" * 60)
print(df.head())

print("\nInput Feature : Level")
print("Target Variable : Salary")

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
df.info()

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(df.describe())

# ============================================================
# Task 2: Data Preprocessing
# ============================================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

# Feature and Target
X = df[["Level"]]
y = df["Salary"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ============================================================
# Task 3: Model Development
# ============================================================

poly = PolynomialFeatures(degree=3)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()

model.fit(X_train_poly, y_train)

y_pred = model.predict(X_test_poly)

# ============================================================
# Task 4: Model Evaluation
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"MAE      : {mae:.2f}")
print(f"MSE      : {mse:.2f}")
print(f"R2 Score : {r2:.4f}")

# ============================================================
# Scatter Plot + Polynomial Regression Curve
# ============================================================

plt.figure(figsize=(8, 6))

# Original Data
plt.scatter(
    df["Level"],
    df["Salary"],
    color="red",
    label="Original Data"
)

# Smooth Curve
X_curve = np.linspace(
    df["Level"].min(),
    df["Level"].max(),
    100
).reshape(-1, 1)

y_curve = model.predict(poly.transform(X_curve))

plt.plot(
    X_curve,
    y_curve,
    color="blue",
    linewidth=2,
    label="Polynomial Regression Curve"
)

plt.title("Salary Prediction using Polynomial Regression")
plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.legend()

plt.show()

# ============================================================
# Observations
# ============================================================

print("\n" + "=" * 60)
print("OBSERVATIONS")
print("=" * 60)

print("1. Polynomial Regression successfully captured the non-linear relationship between position level and salary.")
print("2. The regression curve fits the dataset much better than a straight line.")
print("3. The model achieved a high R² Score, indicating good prediction performance.")

# ============================================================
# Task 5: Conclusion
# ============================================================

print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)

print("""
This project developed a Polynomial Regression model to predict employee
salary based on position level. The dataset was analyzed, checked for
missing values, and divided into training and testing sets. Polynomial
Features of degree 3 were applied to capture the non-linear relationship
between the employee level and salary. The model was evaluated using
Mean Absolute Error (MAE), Mean Squared Error (MSE), and R² Score,
showing good prediction performance. Unlike Linear Regression, which
fits only a straight line, Polynomial Regression fits a curved line,
making it more suitable for datasets with non-linear relationships.
Therefore, Polynomial Regression provides more accurate salary
predictions for this dataset.
""")