import numpy as np
import pickle
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Load the trained linear regression model
with open('linear_model.pkl', 'rb') as f:
    model = pickle.load(f)

# HTML & CSS Template combined into a single string
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Performance Predictor</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        body {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
            color: #f8fafc;
        }
        .card {
            background: rgba(30, 41, 59, 0.7);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 40px;
            width: 100%;
            max-width: 550px;
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3);
        }
        h1 {
            font-size: 1.75rem;
            margin-bottom: 8px;
            text-align: center;
            color: #38bdf8;
        }
        p.subtitle {
            text-align: center;
            font-size: 0.9rem;
            color: #94a3b8;
            margin-bottom: 28px;
        }
        .form-group {
            margin-bottom: 18px;
        }
        label {
            display: block;
            font-size: 0.875rem;
            font-weight: 600;
            margin-bottom: 6px;
            color: #cbd5e1;
        }
        input, select {
            width: 100%;
            padding: 12px 14px;
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 8px;
            color: #ffffff;
            font-size: 0.95rem;
            transition: all 0.2s ease;
        }
        input:focus, select:focus {
            outline: none;
            border-color: #38bdf8;
            box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.2);
        }
        button {
            width: 100%;
            padding: 14px;
            background: #0284c7;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            margin-top: 10px;
            transition: background 0.2s ease;
        }
        button:hover {
            background: #0369a1;
        }
        .result-box {
            margin-top: 24px;
            padding: 16px;
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid #38bdf8;
            border-radius: 8px;
            text-align: center;
        }
        .result-box h2 {
            font-size: 1.1rem;
            color: #38bdf8;
        }
        .result-box .score {
            font-size: 2rem;
            font-weight: 700;
            margin-top: 4px;
            color: #ffffff;
        }
    </style>
</head>
<body>
    <div class="card">
        <h1>Performance Score Predictor</h1>
        <p class="subtitle">Enter the student metrics below to calculate predicted output</p>
        
        <form action="/predict" method="POST">
            <div class="form-group">
                <label for="hours_studied">Hours Studied</label>
                <input type="number" step="any" id="hours_studied" name="hours_studied" placeholder="e.g. 7" required>
            </div>
            
            <div class="form-group">
                <label for="previous_scores">Previous Scores</label>
                <input type="number" step="any" id="previous_scores" name="previous_scores" placeholder="e.g. 85" required>
            </div>
            
            <div class="form-group">
                <label for="extracurricular">Extracurricular Activities</label>
                <select id="extracurricular" name="extracurricular" required>
                    <option value="1">Yes</option>
                    <option value="0">No</option>
                </select>
            </div>
            
            <div class="form-group">
                <label for="sleep_hours">Sleep Hours</label>
                <input type="number" step="any" id="sleep_hours" name="sleep_hours" placeholder="e.g. 8" required>
            </div>
            
            <div class="form-group">
                <label for="sample_papers">Sample Question Papers Practiced</label>
                <input type="number" step="any" id="sample_papers" name="sample_papers" placeholder="e.g. 5" required>
            </div>
            
            <button type="submit">Predict Score</button>
        </form>

        {% if prediction_text is not none %}
        <div class="result-box">
            <h2>Predicted Score</h2>
            <div class="score">{{ prediction_text }}</div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE, prediction_text=None)

@app.route('/predict', methods=['POST'])
def predict():
    # Extract feature inputs from form in the exact feature array order:
    # ['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 'Sleep Hours', 'Sample Question Papers Practiced']
    features = [
        float(request.form['hours_studied']),
        float(request.form['previous_scores']),
        float(request.form['extracurricular']),
        float(request.form['sleep_hours']),
        float(request.form['sample_papers'])
    ]
    
    final_features = [np.array(features)]
    prediction = model.predict(final_features)
    output = round(prediction[0], 2)
    
    return render_template_string(HTML_TEMPLATE, prediction_text=output)

if __name__ == '__main__':
    app.run(debug=True)
