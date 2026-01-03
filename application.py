import sys
import os
import pandas as pd
from flask import Flask, request, render_template

# Add src folder to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

# Import your pipeline and exception
from pipeline.predict_pipeline import CustomData, PredictPipeline
from exception import customException

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        data = CustomData(
            gender=request.form.get("gender"),
            race_ethnicity=request.form.get("race_ethnicity"),
            parental_level_of_education=request.form.get("parental_level_of_education"),
            lunch=request.form.get("lunch"),
            test_preparation_course=request.form.get("test_preparation_course"),
            reading_score=float(request.form.get("reading_score")),
            writing_score=float(request.form.get("writing_score"))
        )

        # Convert to dataframe
        input_df = data.get_data_as_data_frame()

        # Make prediction
        predict_pipeline = PredictPipeline()
        prediction = predict_pipeline.predict(input_df)

        # Show result
        return render_template("results.html", prediction_text=f"Predicted Score: {prediction[0]}")

    except Exception as e:
        return f"Error Occurred: {e}"

if __name__ == "__main__":
    app.run(debug=True)

