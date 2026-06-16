"""
train_kc.py - train the Kc (crop coefficient) model.

Learns FAO-56 Kc from crop features (category one-hot, plant height) and the
growth-stage index. A RandomForest inside a pipeline that one-hot encodes the
category, so the model generalises by crop type rather than memorising names.

Run (from backend/):  python -m ml.train_kc
"""

import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error

from ml.crop_data import CATEGORIES, CROP_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'kc_train.csv')
MODEL_OUT = os.path.join(HERE, 'models', 'kc_model.pkl')

# 'crop' identity makes the model accurate on known crops (e.g. flooded rice,
# an outlier in its category); 'category'/'height_m' let it generalise to crops
# it hasn't seen by type.
KC_FEATURES = ['crop', 'category', 'height_m', 'stage_idx']


def build_pipeline():
    pre = ColumnTransformer([
        ('crop', OneHotEncoder(categories=[CROP_NAMES], handle_unknown='ignore'),
         ['crop']),
        ('cat', OneHotEncoder(categories=[CATEGORIES], handle_unknown='ignore'),
         ['category']),
    ], remainder='passthrough')  # height_m, stage_idx pass through numerically
    # bootstrap=False: with only 4 samples per crop we want the model to fit the
    # FAO-56 values tightly (the runtime Kc query is always a known crop), not
    # smooth them away. Category/height still carry cross-crop signal.
    return Pipeline([
        ('pre', pre),
        ('rf', RandomForestRegressor(n_estimators=200, bootstrap=False,
                                     random_state=42)),
    ])


def main():
    df = pd.read_csv(DATA)
    X = df[KC_FEATURES]
    y = df['kc']

    pipe = build_pipeline()

    # Small dataset -> cross-validate instead of a single holdout.
    cv_mae = -cross_val_score(pipe, X, y, cv=5,
                              scoring='neg_mean_absolute_error').mean()
    pipe.fit(X, y)
    train_mae = mean_absolute_error(y, pipe.predict(X))
    print(f"Kc model   |  rows={len(df)}  CV MAE={cv_mae:.3f}  train MAE={train_mae:.3f}")

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump({'model': pipe, 'features': KC_FEATURES}, MODEL_OUT)
    print(f"Saved -> {MODEL_OUT}")


if __name__ == '__main__':
    main()
