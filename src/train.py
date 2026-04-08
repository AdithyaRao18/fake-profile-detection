"""
Train Random Forest, SVM, and LSTM models on the fake profile dataset.
Run from the project root:  python src/train.py
"""

import os
import sys
import json
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, accuracy_score
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Reshape
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import Input

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from preprocess import load_and_preprocess

os.makedirs('models', exist_ok=True)
os.makedirs('reports', exist_ok=True)


def eval_metrics(y_true, y_pred, name):
    report = {
        "model":     name,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred,    zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred,        zero_division=0), 4),
    }
    print(f"\n{'='*45}")
    print(f"  {name}")
    print(f"{'='*45}")
    print(classification_report(y_true, y_pred, target_names=["Real", "Fake"],
                                 zero_division=0))
    return report


def save_confusion_matrix(y_true, y_pred, name, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Real', 'Fake'])
    ax.set_yticklabels(['Real', 'Fake'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {name}')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    plt.close()
    print(f"[INFO] Saved confusion matrix → {filename}")


# ── Load data ─────────────────────────────────────────────────
X_train, y_train, X_test, y_test, n_features = load_and_preprocess()
all_metrics = []

# ── 1. Random Forest ──────────────────────────────────────────
print("\n[TRAINING] Random Forest ...")
rf = RandomForestClassifier(n_estimators=200, max_depth=15,
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
all_metrics.append(eval_metrics(y_test, rf_preds, "Random Forest"))
save_confusion_matrix(y_test, rf_preds, "Random Forest",
                      "reports/cm_random_forest.png")
joblib.dump(rf, 'models/random_forest.pkl')
print("[INFO] Saved → models/random_forest.pkl")

# ── 2. SVM ────────────────────────────────────────────────────
print("\n[TRAINING] SVM ...")
svm = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
svm.fit(X_train, y_train)
svm_preds = svm.predict(X_test)
all_metrics.append(eval_metrics(y_test, svm_preds, "SVM"))
save_confusion_matrix(y_test, svm_preds, "SVM",
                      "reports/cm_svm.png")
joblib.dump(svm, 'models/svm.pkl')
print("[INFO] Saved → models/svm.pkl")

# ── 3. LSTM (small dataset friendly) ─────────────────────────
print("\n[TRAINING] LSTM ...")

# For small tabular datasets, use a lightweight dense+LSTM hybrid
# reshape: (samples, timesteps=1, features)
X_train_lstm = X_train.reshape((X_train.shape[0], 1, n_features))
X_test_lstm  = X_test.reshape((X_test.shape[0],  1, n_features))

tf.random.set_seed(42)

from tensorflow.keras.layers import LSTM

lstm_model = Sequential([
    Input(shape=(1, n_features)),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

lstm_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

lstm_model.summary()

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=5, verbose=1, min_lr=1e-5)
]

lstm_model.fit(
    X_train_lstm, y_train,
    epochs=100,
    batch_size=16,          # smaller batch = more updates per epoch
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

lstm_preds = (lstm_model.predict(X_test_lstm) > 0.5).astype(int).flatten()
all_metrics.append(eval_metrics(y_test, lstm_preds, "LSTM"))
save_confusion_matrix(y_test, lstm_preds, "LSTM",
                      "reports/cm_lstm.png")
lstm_model.save('models/lstm_model.keras')
print("[INFO] Saved → models/lstm_model.keras")

# ── Save metrics summary ──────────────────────────────────────
with open('reports/metrics_summary.json', 'w') as f:
    json.dump(all_metrics, f, indent=2)

print("\n" + "="*45)
print("  FINAL MODEL COMPARISON")
print("="*45)
print(f"{'Model':<18} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
print("-"*45)
for m in all_metrics:
    print(f"{m['model']:<18} {m['accuracy']:>6.4f} {m['precision']:>6.4f} "
          f"{m['recall']:>6.4f} {m['f1']:>6.4f}")

print("\n[DONE] All models trained and saved.")
print("       Run: python app/app.py   to start the Flask server.")
