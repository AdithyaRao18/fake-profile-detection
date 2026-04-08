"""
Flask web application for Fake Profile Detection.
Run from project root:  python app/app.py
Then open:              http://localhost:5000
"""

import os
import sys

# ── Ensure src/ is importable ─────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from flask import Flask, request, render_template, jsonify
from predict import predict_profile

app = Flask(__name__, template_folder='templates')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json() or request.form.to_dict()
        result = predict_profile(data)
        return jsonify(result)
    except FileNotFoundError:
        return jsonify({
            "error": "Models not found. Please run 'python src/train.py' first."
        }), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/health')
def health():
    return jsonify({"status": "ok"})


if __name__ == '__main__':
    print("="*50)
    print("  Fake Profile Detector — Flask Server")
    print("  Open: http://localhost:5000")
    print("="*50)
    app.run(debug=True, host='0.0.0.0', port=5000)
