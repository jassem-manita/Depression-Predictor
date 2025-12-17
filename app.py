from typing import Any
from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
import logging

# Load the trained model
# model_path = os.path.join(os.path.dirname(__file__), 'assets/best_model.joblib')
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
model_path = os.path.join(os.path.dirname(__file__), 'assets/best_model.joblib')

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

try:
    model = joblib.load(model_path)
except Exception:
    logging.exception("Failed to load model artifact")
    raise

feature_encoders_path = os.path.join(os.path.dirname(__file__), 'assets/feature_encoders.joblib')
scaler_path = os.path.join(os.path.dirname(__file__), 'assets/scaler.joblib')
target_encoder_path = os.path.join(os.path.dirname(__file__), 'assets/target_encoder.joblib')

# Check if the encoder and scaler files exist
if not os.path.exists(feature_encoders_path):
    raise FileNotFoundError(f"Feature encoders file not found: {feature_encoders_path}")
if not os.path.exists(scaler_path):
    raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
if not os.path.exists(target_encoder_path):
    raise FileNotFoundError(f"Target encoder file not found: {target_encoder_path}")

feature_encoders = joblib.load(feature_encoders_path)
scaler = joblib.load(scaler_path)
target_encoder = joblib.load(target_encoder_path)


@app.after_request
def set_security_headers(response):
    """Add a few basic headers to make the app a bit harder to exploit.

    These are not a complete solution, but they help against clickjacking
    and reduce some XSS-related risks.
    """
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Content-Security-Policy'] = "default-src 'self'"
    return response


@app.errorhandler(500)
def handle_500(e):
    app.logger.exception(e)
    return "Internal server error", 500

if __name__ == '__main__':
    debug = os.getenv('FLASK_DEBUG') == '1'
    host = os.getenv('FLASK_HOST', '127.0.0.1')
    app.run(debug=debug, host=host)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict() -> Any:
    # Required fields
    required = [
        'gender', 'age', 'academic_pressure', 'study_satisfaction', 'sleep_duration',
        'dietary_habits', 'suicidal_thoughts', 'study_hours', 'financial_stress', 'family_history'
    ]

    for field in required:
        if not request.form.get(field):
            return f"Missing field: {field}", 400

    try:
        gender = request.form.get('gender')
        age = int(request.form.get('age'))
        academic_pressure = int(request.form.get('academic_pressure'))
        study_satisfaction = int(request.form.get('study_satisfaction'))
        sleep_duration = request.form.get('sleep_duration')
        dietary_habits = request.form.get('dietary_habits')
        suicidal_thoughts = request.form.get('suicidal_thoughts')
        study_hours = int(request.form.get('study_hours'))
        financial_stress = int(request.form.get('financial_stress'))
        family_history = request.form.get('family_history')
    except (ValueError, TypeError):
        return "Invalid input types", 400

    try:
        input_data = preprocess_input(
            gender, age, academic_pressure, study_satisfaction,
            sleep_duration, dietary_habits, suicidal_thoughts,
            study_hours, financial_stress, family_history
        )
        prediction = model.predict(input_data)[0]
        if target_encoder:
            prediction = target_encoder.inverse_transform([int(prediction)])[0]
        return render_template('results.html', prediction=prediction)
    except Exception:
        app.logger.exception('Prediction failed')
        return "Internal server error", 500

def preprocess_input(gender, age, academic_pressure, study_satisfaction, sleep_duration, dietary_habits, suicidal_thoughts, study_hours, financial_stress, family_history):
    # Create a DataFrame from the input data
    input_df = pd.DataFrame({
        'Gender': [gender],
        'Age': [age],
        'Academic Pressure': [academic_pressure],
        'Study Satisfaction': [study_satisfaction],
        'Sleep Duration': [sleep_duration],
        'Dietary Habits': [dietary_habits],
        'Have you ever had suicidal thoughts ?': [suicidal_thoughts],
        'Study Hours': [study_hours],
        'Financial Stress': [financial_stress],
        'Family History of Mental Illness': [family_history]
    })

    for col, encoder in feature_encoders.items():
        if col in input_df:
            input_df[col] = encoder.transform(input_df[col])

    # Ensure numerical columns match the scaler training
    numerical_cols = ['Age', 'Academic Pressure', 'Study Satisfaction', 
                      'Study Hours', 'Financial Stress']
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # Convert to NumPy array for prediction
    input_data_transformed = input_df.values  # No need to reshape here
    return input_data_transformed

if __name__ == '__main__':
    debug = os.getenv('FLASK_DEBUG') == '1'
    host = os.getenv('FLASK_HOST', '127.0.0.1')
    app.run(debug=debug, host=host)