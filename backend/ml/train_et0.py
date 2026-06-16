"""
train_et0.py - train the ET0 regression model.

Learns FAO-56 Penman-Monteith ET0 from ordinary daily weather features, using the
archive's et0_fao_evapotranspiration as the label. A GradientBoosting regressor;
evaluated on a held-out split and saved with joblib.

Run (from backend/):  python -m ml.train_et0
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'et0_train.csv')
MODEL_OUT = os.path.join(HERE, 'models', 'et0_model.pkl')

# The exact feature order the model expects (predict.py must match this).
ET0_FEATURES = ['temp_max', 'temp_min', 'temp_mean',
                'rh_max', 'rh_min', 'wind_max', 'radiation_sum']


def main():
    df = pd.read_csv(DATA)
    X = df[ET0_FEATURES]
    y = df['et0']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    model = GradientBoostingRegressor(
        n_estimators=400, max_depth=3, learning_rate=0.05,
        subsample=0.9, random_state=42,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    print(f"ET0 model  |  rows={len(df)}  MAE={mae:.3f} mm/day  R2={r2:.4f}")

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump({'model': model, 'features': ET0_FEATURES}, MODEL_OUT)
    print(f"Saved -> {MODEL_OUT}")


if __name__ == '__main__':
    main()
