
import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("Salary Prediction.csv")

X = df[["YearsExperience"]]
y = df["Salary"]

# Train Linear Regression model
model = LinearRegression()
model.fit(X, y)

# Save trained model
with open("salary_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as salary_model.pkl")