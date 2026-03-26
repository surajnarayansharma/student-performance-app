import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Load data
data = pd.read_csv("data/students.csv")

X = data[["study_hours", "attendance", "assignments", "midterm"]]
y = data["final_grade"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/student_performance_model.pkl")

print("Model trained and saved successfully!")