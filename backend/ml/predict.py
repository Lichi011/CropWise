"""
predict.py - runtime inference for the trained Kc and ET0 models.

agro.py imports this instead of reading the FAO-56 tables directly:
  - predict_et0_daily(rows)  -> per-day ET0 (mm) from plain weather features
  - predict_kc(crop, stage, kc_override) -> (kc, source)

Models are loaded once (lazily) and cached. If a model file is missing, a clear
RuntimeError tells you to run the training scripts.
"""

import os
import joblib
import pandas as pd

from ml.crop_data import CROP_TABLE, STAGE_TO_IDX

HERE = os.path.dirname(os.path.abspath(__file__))
ET0_MODEL_PATH = os.path.join(HERE, 'models', 'et0_model.pkl')
KC_MODEL_PATH = os.path.join(HERE, 'models', 'kc_model.pkl')

_et0 = None  # {'model', 'features'}
_kc = None   # {'model', 'features'}


def _load_et0():
    global _et0
    if _et0 is None:
        if not os.path.exists(ET0_MODEL_PATH):
            raise RuntimeError(
                "ET0 model not found. Run: python -m ml.generate_et0_data && python -m ml.train_et0"
            )
        _et0 = joblib.load(ET0_MODEL_PATH)
    return _et0


def _load_kc():
    global _kc
    if _kc is None:
        if not os.path.exists(KC_MODEL_PATH):
            raise RuntimeError(
                "Kc model not found. Run: python -m ml.generate_kc_data && python -m ml.train_kc"
            )
        _kc = joblib.load(KC_MODEL_PATH)
    return _kc


def models_available():
    """True if both trained model files are on disk."""
    return os.path.exists(ET0_MODEL_PATH) and os.path.exists(KC_MODEL_PATH)


def predict_et0_daily(rows):
    """Predict daily ET0 (mm) for a list of weather rows.

    Each row is a dict with: temp_max, temp_min, rh_max, rh_min, wind_max,
    radiation_sum (temp_mean is derived). Returns a list of floats (>= 0)."""
    bundle = _load_et0()
    model, features = bundle['model'], bundle['features']
    df = pd.DataFrame(rows)
    df['temp_mean'] = (df['temp_max'] + df['temp_min']) / 2
    preds = model.predict(df[features])
    return [round(float(max(p, 0.0)), 3) for p in preds]


def predict_kc(crop, stage, kc_override=None):
    """Predict the crop coefficient for crop+stage.

    Known crops -> the trained Kc model (source 'ml_model'). Unknown crops ->
    the caller-supplied kc_override (source 'model_supplied'). Returns
    (kc, source) or raises ValueError if neither is possible."""
    match = next((c for c in CROP_TABLE if c.lower() == (crop or '').lower()), None)
    if match:
        bundle = _load_kc()
        model, features = bundle['model'], bundle['features']
        info = CROP_TABLE[match]
        row = pd.DataFrame([{
            'crop': match,
            'category': info['category'],
            'height_m': info['height_m'],
            'stage_idx': STAGE_TO_IDX.get(stage, STAGE_TO_IDX['Flowering']),
        }])[features]
        kc = round(float(model.predict(row)[0]), 3)
        return kc, 'ml_model'
    if kc_override is not None:
        return round(float(kc_override), 3), 'model_supplied'
    raise ValueError(
        f"'{crop}' is not a known crop and no Kc was supplied for it."
    )
