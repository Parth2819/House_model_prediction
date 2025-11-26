from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "house_price_model.pkl")
model = joblib.load(MODEL_PATH)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        area_sqft = float(request.form["area_sqft"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        stories = int(request.form["stories"])
        parking = int(request.form["parking"])
        city_index = int(request.form["city_index"])

        features = np.array([[area_sqft, bedrooms, bathrooms, stories, parking, city_index]])

        price = model.predict(features)[0]
        price = round(price, 2)

        return render_template(
            "index.html",
            prediction=price,
            form_values={
                "area_sqft": area_sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "stories": stories,
                "parking": parking,
                "city_index": city_index,
            },
        )
    except Exception as e:
        return render_template(
            "index.html",
            prediction=None,
            error=str(e),
            form_values=request.form,
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
