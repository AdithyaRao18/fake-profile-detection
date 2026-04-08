import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import joblib
import os
import sys

# All numeric feature columns in the dataset
FEATURE_COLS = [
    'profile pic',
    'nums/length username',
    'fullname words',
    'nums/length fullname',
    'name==username',
    'description length',
    'external URL',
    'private',
    '#posts',
    '#followers',
    '#follows'
]

TARGET_COL = 'fake'


def load_and_preprocess(
    train_path='data/train.csv',
    test_path='data/test.csv',
    save_scaler=True
):
    """
    Load raw CSVs, scale features, apply SMOTE on training set.
    Returns: X_train_res, y_train_res, X_test_scaled, y_test, n_features
    """

    # ── Load ──────────────────────────────────────────────────
    if not os.path.exists(train_path):
        sys.exit(f"[ERROR] Could not find {train_path}. "
                 "Please place train.csv and test.csv inside the data/ folder.")

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    print(f"[INFO] Train rows: {len(train_df)} | Test rows: {len(test_df)}")

    # ── Validate columns ──────────────────────────────────────
    for col in FEATURE_COLS + [TARGET_COL]:
        if col not in train_df.columns:
            sys.exit(f"[ERROR] Column '{col}' not found in train.csv. "
                     f"Available columns: {list(train_df.columns)}")

    # ── Features / Target ─────────────────────────────────────
    X_train = train_df[FEATURE_COLS].fillna(0).astype(float)
    y_train = train_df[TARGET_COL].astype(int)

    X_test  = test_df[FEATURE_COLS].fillna(0).astype(float)
    y_test  = test_df[TARGET_COL].astype(int)

    # ── Normalize ─────────────────────────────────────────────
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── SMOTE ─────────────────────────────────────────────────
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)

    print(f"[INFO] After SMOTE — Train: {X_train_res.shape} | "
          f"Class balance: {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

    # ── Save scaler ───────────────────────────────────────────
    if save_scaler:
        os.makedirs('models', exist_ok=True)
        joblib.dump(scaler, 'models/scaler.pkl')
        print("[INFO] Scaler saved to models/scaler.pkl")

    return X_train_res, y_train_res, X_test_scaled, y_test, len(FEATURE_COLS)


if __name__ == '__main__':
    load_and_preprocess()
    print("[DONE] Preprocessing complete.")
