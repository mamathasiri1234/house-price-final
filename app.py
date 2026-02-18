from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("best_house_model.pkl")


@app.route("/", methods=["GET", "POST"])
def index():
    predicted_price = None

    area = bedrooms = bathrooms = parking = age = 0

    if request.method == "POST":
        area = int(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        parking = int(request.form["parking"])
        age = int(request.form["age"])
        location = int(request.form["location"])

        features = np.array([[area, bedrooms, bathrooms, parking, age, location]])
        predicted_price = round(model.predict(features)[0], 2)

    return render_template(
        "index.html",
        predicted_price=predicted_price,
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        parking=parking,
        age=age,
    )


if __name__ == "__main__":
    app.run(debug=True)
