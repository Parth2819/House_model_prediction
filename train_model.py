import numpy as np
from sklearn.linear_model import LinearRegression
import joblib
import os

np.random.seed(42)
n_samples = 1500

area_sqft = np.random.uniform(500, 3500, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
bathrooms = np.random.randint(1, 4, n_samples)
stories = np.random.randint(1, 4, n_samples)
parking = np.random.randint(0, 3, n_samples)
city_index = np.random.randint(0, 5, n_samples)

base_price = 2000000
price = (
    base_price
    + area_sqft * 4500
    + bedrooms * 150000
    + bathrooms * 100000
    + stories * 75000
    + parking * 50000
    + city_index * 250000
    + np.random.normal(0, 200000, n_samples)
)

X = np.column_stack(
    [area_sqft, bedrooms, bathrooms, stories, parking, city_index]
)

y = price

model = LinearRegression()
model.fit(X, y)

os.makedirs("models", exist_ok=True)

model_path = os.path.join("models", "house_price_model.pkl")
joblib.dump(model, model_path)

print(f"Model trained and saved to {model_path}")
