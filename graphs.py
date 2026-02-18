import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("house_data.csv")

# Area vs Price
plt.scatter(data["area"], data["price"])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.show()

# Bedrooms vs Avg Price
data.groupby("bedrooms")["price"].mean().plot(kind="bar")
plt.title("Bedrooms vs Avg Price")
plt.ylabel("Price")
plt.show()
