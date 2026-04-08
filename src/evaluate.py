"""
Reload saved models and re-evaluate on test set.
Run from project root:  python src/evaluate.py
"""

import os
import sys
import json
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve
)
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from preprocess import load_and_preprocess

os.makedirs('reports', exist_ok=True)

_, _, X_test, y_test, n_features = load_and_preprocess(save_scaler=False)

# ── Load models ───────────────────────────────────────────────
rf   = joblib.load('models/random_forest.pkl')
svm  = joblib.load('models/svm.pkl')
lstm = tf.keras.models.load_model('models/lstm_model.keras')

X_test_lstm = X_test.reshape((X_test.shape[0], 1, n_features))

models = {
    "Random Forest": (rf.predict(X_test),
                      rf.predict_proba(X_test)[:, 1]),
    "SVM":           (svm.predict(X_test),
                      svm.predict_proba(X_test)[:, 1]),
    "LSTM":          ((lstm.predict(X_test_lstm) > 0.5).astype(int).flatten(),
                       lstm.predict(X_test_lstm).flatten()),
}

# ── ROC Curve ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for name, (preds, probs) in models.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    print(f"\n[{name}]")
    print(classification_report(y_test, preds,
                                 target_names=["Real", "Fake"]))

ax.plot([0, 1], [0, 1], 'k--')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve — All Models')
ax.legend()
plt.tight_layout()
plt.savefig('reports/roc_curve.png', dpi=100)
print("\n[INFO] ROC curve saved → reports/roc_curve.png")
print("[DONE] Evaluation complete.")
