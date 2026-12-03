import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Data load karna
homes = pd.read_csv("real_estate.csv")
homes["distance_100m"] = homes["X3 distance to the nearest MRT station"] / 100
X = homes[["distance_100m"]]
y = homes["Y house price of unit area"]

# (a) Model fit karna
model = LinearRegression()
model.fit(X, y)
print(f"Slope: {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

# (b) 500m (5 units of 100m) par prediction
new_data = pd.DataFrame({"distance_100m": [5]})
pred = model.predict(new_data)[0]
print(f"Predicted price at 500m: {pred:.2f}")

# (c) Plot banana aur save karna
plt.scatter(X, y, alpha=0.6, label="Actual Data")
plt.plot(X, model.predict(X), color="red", linewidth=2, label="Fitted Line")
plt.xlabel("Distance to Nearest MRT Station (100m)")
plt.ylabel("House Price of Unit Area (10,000 NTD/ping)")
plt.title("Housing Price vs. Distance to MRT")
plt.legend()
plt.savefig("task1_housing.png", dpi=300, bbox_inches="tight")
plt.close()