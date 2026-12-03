import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Data load aur duplicates khatam karna
concrete = pd.read_csv("concrete_strength.csv").drop_duplicates()
target = "Concrete compressive strength"
X = concrete.drop(columns=target)
y = concrete[target]

# (a) 80/20 Train-Test split aur Linear Baseline
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
print(f"Training rows: {len(X_train)}, Test rows: {len(X_test)}")

folds = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_root_mean_squared_error"

linear_rmse = -cross_val_score(LinearRegression(), X_train, y_train, cv=folds, scoring=scoring)
print(f"Linear Baseline Mean CV RMSE: {linear_rmse.mean():.2f} MPa")

# (b) GridSearchCV with Polynomial, Scaling, and Ridge
pipe = Pipeline([
    ("poly", PolynomialFeatures(include_bias=False)),
    ("scale", StandardScaler()),
    ("ridge", Ridge())
])

grid = {
    "poly__degree": [1, 2, 3],
    "ridge__alpha": [0.01, 0.1, 1, 10, 100]
}

search = GridSearchCV(pipe, grid, cv=folds, scoring=scoring, refit=True)
search.fit(X_train, y_train)

# Top 3 settings print karna
results = pd.DataFrame(search.cv_results_)
top3 = results.sort_values("rank_test_score").head(3)
print("\nTop 3 Settings:")
for _, row in top3.iterrows():
    print(f"Rank {int(row['rank_test_score'])}: {row['params']} -> Mean CV RMSE: {-row['mean_test_score']:.2f} MPa")

# (c) Test set evaluation aur Plot
y_pred = search.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
print(f"\nTest RMSE: {test_rmse:.2f} MPa")
print(f"Test MAE: {test_mae:.2f} MPa")

plt.scatter(y_test, y_pred, alpha=0.6)
min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", label="y = x (Perfect Fit)")
plt.xlabel("Actual Strength (MPa)")
plt.ylabel("Predicted Strength (MPa)")
plt.title("Actual vs. Predicted Concrete Strength")
plt.legend()
plt.savefig("task3_concrete.png", dpi=300, bbox_inches="tight")
plt.close()