from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model/student_performance_model.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    study_hours = float(request.form["study_hours"])
    attendance = float(request.form["attendance"])
    assignments = float(request.form["assignments"])
    midterm = float(request.form["midterm"])

    data = np.array([[study_hours, attendance, assignments, midterm]])
    prediction = model.predict(data)[0]

    if prediction == "Pass":
        title = "🎉 Congratulations!"
        message = "You passed! Keep going and achieve more!"
        color = "#4CAF50"
    else:
        title = "😔 Sorry, You Did Not Pass"
        message = "Don't give up! Learn, improve, and rise stronger!"
        color = "#FF3B3B"

    # Pass variables to result.html
    return render_template("result.html", title=title, message=message, color=color)

if __name__ == "__main__":
    app.run(debug=True)