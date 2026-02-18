import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

data = pd.read_csv("house_data.csv")

X = data.drop("price", axis=1)
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear": LinearRegression(),
    "Tree": DecisionTreeRegressor(),
    "Forest": RandomForestRegressor()
}

best_model = None
best_score = -1

for name, model in models.items():
    model.fit(X_train, y_train)
    score = r2_score(y_test, model.predict(X_test))
    print(name, "R2:", score)

    if score > best_score:
        best_score = score
        best_model = model

joblib.dump(best_model, "best_house_model.pkl")
print("✅ Best model saved")
