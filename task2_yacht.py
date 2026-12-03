import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score

# Data load karna (headerless file)
yachts = pd.read_csv("yacht_hydrodynamics.data", sep=r"\s+", header=None)
X = yachts[[5]]  # Froude number
y = yachts[6]    # Residuary resistance

# (a) Linear aur Quadratic models banana
linear_model = LinearRegression()
quadratic_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("linear", LinearRegression())
])

# (b) 5-Fold Cross-Validation
folds = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_root_mean_squared_error"

linear_rmse = -cross_val_score(linear_model, X, y, cv=folds, scoring=scoring)
quad_rmse = -cross_val_score(quadratic_model, X, y, cv=folds, scoring=scoring)

print("Linear Fold RMSEs:", linear_rmse.round(2), "| Mean:", round(linear_rmse.mean(), 2))
print("Quadratic Fold RMSEs:", quad_rmse.round(2), "| Mean:", round(quad_rmse.mean(), 2))