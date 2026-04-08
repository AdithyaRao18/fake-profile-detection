"""
Standalone inference helper — used by Flask app and for quick CLI testing.
Run from project root:
    python src/predict.py
"""

import os
import sys
import numpy as np
import joblib
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from preprocess import FEATURE_COLS

# ── Load artifacts once (module-level cache) ──────────────────
_scaler     = None
_rf_model   = None
_svm_model  = None
_lstm_model = None


def _load_models():
    global _scaler, _rf_model, _svm_model, _lstm_model
    if _scaler is None:
        _scaler     = joblib.load('models/scaler.pkl')
        _rf_model   = joblib.load('models/random_forest.pkl')
        _svm_model  = joblib.load('models/svm.pkl')
        _lstm_model = tf.keras.models.load_model('models/lstm_model.keras')


def predict_profile(feature_dict: dict) -> dict:
    """
    Args:
        feature_dict: {feature_name: value, ...}  (keys = FEATURE_COLS)
    Returns:
        {
          "final_label": "FAKE" | "REAL",
          "confidence": float (0-1),
          "votes": {"Random Forest": "FAKE"|"REAL", "SVM": ..., "LSTM": ...}
        }
    """
    _load_models()

    input_arr = np.array(
        [[float(feature_dict.get(f, 0)) for f in FEATURE_COLS]]
    )
    scaled = _scaler.transform(input_arr)
    lstm_input = scaled.reshape(1, 1, len(FEATURE_COLS))

    rf_pred   = int(_rf_model.predict(scaled)[0])
    svm_pred  = int(_svm_model.predict(scaled)[0])
    lstm_prob = float(_lstm_model.predict(lstm_input)[0][0])
    lstm_pred = int(lstm_prob > 0.5)

    votes     = [rf_pred, svm_pred, lstm_pred]
    avg_prob  = (
        _rf_model.predict_proba(scaled)[0][1] +
        _svm_model.predict_proba(scaled)[0][1] +
        lstm_prob
    ) / 3

    final = 1 if sum(votes) >= 2 else 0

    def label(v): return "FAKE" if v else "REAL"

    return {
        "final_label": label(final),
        "confidence":  round(avg_prob, 4),
        "votes": {
            "Random Forest": label(rf_pred),
            "SVM":           label(svm_pred),
            "LSTM":          label(lstm_pred),
        }
    }


# ── Quick CLI test ────────────────────────────────────────────
if __name__ == '__main__':
    sample_real = {
        'profile pic': 1, 'nums/length username': 0.05,
        'fullname words': 2, 'nums/length fullname': 0.0,
        'name==username': 0, 'description length': 90,
        'external URL': 1, 'private': 0,
        '#posts': 80, '#followers': 1200, '#follows': 400
    }
    sample_fake = {
        'profile pic': 0, 'nums/length username': 0.6,
        'fullname words': 0, 'nums/length fullname': 0.5,
        'name==username': 1, 'description length': 0,
        'external URL': 0, 'private': 0,
        '#posts': 1, '#followers': 12, '#follows': 7500
    }
    print("REAL profile →", predict_profile(sample_real))
    print("FAKE profile →", predict_profile(sample_fake))
