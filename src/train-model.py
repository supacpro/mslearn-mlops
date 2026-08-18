import os
import argparse
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--training-data", type=str, help="Path to training data")
args = parser.parse_args()

# Load training data
print("Loading data...")
df = pd.read_csv(args.training_data)

# Split data
print("Splitting data...")
X = df.drop("Diabetic", axis=1)
y = df["Diabetic"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate model
score = model.score(X_test, y_test)
print(f"Model accuracy: {score}")

# Save model
print("Saving model...")
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")
