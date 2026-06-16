"""
agro.py - the agronomic engine for the Weather Crop Analysis system.

Crop water requirement, the FAO-56 way, but with the two physical quantities now
supplied by trained ML models instead of a lookup table / the weather API's own
ET0:

    Crop water requirement   ETc = ET0 * Kc
    Net irrigation need      NIR = max(ETc - effective rainfall, 0)

    ET0 = reference evapotranspiration (mm). Predicted by ml/et0_model from plain
          daily weather features. The Open-Meteo forecast is used ONLY to get
          those weather features (temperature, humidity, wind, radiation, rain) -
          we no longer read its et0_fao_evapotranspiration.
    Kc  = crop coefficient. Predicted by ml/kc_model from crop features
          (category, height) and growth stage. See ml/crop_data.py.

The models are trained offline (see backend/ml/). This module just calls them via
ml.predict; everything here stays deterministic given the models + forecast.
"""

import requests
from datetime import datetime

from ml import predict
from ml.crop_data import list_crops as _ml_list_crops


def list_crops():
    """All crops the Kc model was trained on (others need a supplied Kc)."""
    return _ml_list_crops()


# --- Location (free-form name -> coordinates via Open-Meteo geocoding) ------
def geocode_place(name):
    """Resolve a free-form place name (any language) to coordinates using
    Open-Meteo's free geocoding API. Returns a dict with name/state/country and
    lat/lon, or None if nothing is found."""
    if not name or not name.strip():
        return None
    try:
        resp = requests.get(
            'https://geocoding-api.open-meteo.com/v1/search',
            params={'name': name.strip(), 'count': 1, 'language': 'en', 'format': 'json'},
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json().get('results') or []
        if not results:
            return None
        r = results[0]
        return {
            'name': r.get('name'),
            'state': r.get('admin1'),
            'country': r.get('country'),
            'lat': r.get('latitude'),
            'lon': r.get('longitude'),
        }
    except Exception as e:
        print(f"Geocoding failed for '{name}': {e}")
        return None


def get_season_for_month(month):
    """Indian agricultural season for a month (1-12)."""
    if month in (6, 7, 8, 9):
        return 'Kharif'
    if month in (10, 11, 12, 1, 2, 3):
        return 'Rabi'
    return 'Zaid'


# --- Weather forecast (features only) + ML ET0 -----------------------------
# These are the daily weather variables the ET0 model was trained on. The
# forecast API provides exactly these (train/predict parity).
_FORECAST_DAILY = (
    'temperature_2m_max,temperature_2m_min,'
    'relative_humidity_2m_max,relative_humidity_2m_min,'
    'wind_speed_10m_max,shortwave_radiation_sum,precipitation_sum'
)


def get_weather_by_coords(lat, lon, days=5):
    """Fetch a `days`-day forecast for a coordinate and predict ET0 from it.

    Returns total predicted ET0 (mm) over the window, total rainfall (mm), average
    temperature / humidity, and a per-day breakdown (with per-day predicted ET0).
    The Open-Meteo forecast supplies only weather features; ET0 itself comes from
    the trained model.

    Falls back to a typical ET0 (4.5 mm/day) if the API is unavailable."""
    fallback = {
        'et0_mm': round(4.5 * days, 1), 'rainfall_mm': 0.0,
        'temp_c': 25.0, 'humidity_pct': 70.0, 'days': days,
        'source': 'fallback', 'daily': [],
    }
    if lat is None or lon is None:
        return fallback

    try:
        resp = requests.get(
            'https://api.open-meteo.com/v1/forecast',
            params={
                'latitude': lat, 'longitude': lon,
                'daily': _FORECAST_DAILY,
                'forecast_days': days, 'timezone': 'Asia/Kolkata',
            },
            timeout=10,
        )
        resp.raise_for_status()
        d = resp.json().get('daily', {})

        dates = d.get('time', [])
        tmax = d.get('temperature_2m_max', [])
        tmin = d.get('temperature_2m_min', [])
        rhmax = d.get('relative_humidity_2m_max', [])
        rhmin = d.get('relative_humidity_2m_min', [])
        wind = d.get('wind_speed_10m_max', [])
        rad = d.get('shortwave_radiation_sum', [])
        rain = d.get('precipitation_sum', [])

        # Build one feature row per day that has all the inputs the model needs.
        feature_rows, valid_idx = [], []
        for i in range(len(dates)):
            vals = [tmax, tmin, rhmax, rhmin, wind, rad]
            if any(i >= len(a) or a[i] is None for a in vals):
                continue
            feature_rows.append({
                'temp_max': tmax[i], 'temp_min': tmin[i],
                'rh_max': rhmax[i], 'rh_min': rhmin[i],
                'wind_max': wind[i], 'radiation_sum': rad[i],
            })
            valid_idx.append(i)

        if not feature_rows:
            return fallback

        et0_pred = predict.predict_et0_daily(feature_rows)
        et0_by_day = dict(zip(valid_idx, et0_pred))

        # Per-day breakdown so the advisory can reason about timing (rainy days).
        day_rows = []
        for i in range(len(dates)):
            day_rows.append({
                'date': dates[i],
                'rain_mm': rain[i] if i < len(rain) else None,
                'temp_max_c': tmax[i] if i < len(tmax) else None,
                'temp_min_c': tmin[i] if i < len(tmin) else None,
                'et0_mm': et0_by_day.get(i),  # ML-predicted
            })

        temps = [(tmax[i] + tmin[i]) / 2 for i in valid_idx]
        hums = [rhmax[i] for i in valid_idx]
        rain_vals = [v for v in rain if v is not None]

        return {
            'et0_mm': round(sum(et0_pred), 1),
            'rainfall_mm': round(sum(rain_vals), 1),
            'temp_c': round(sum(temps) / len(temps), 1) if temps else 25.0,
            'humidity_pct': round(sum(hums) / len(hums), 1) if hums else 70.0,
            'days': days,
            'source': 'forecast+ml',
            'daily': day_rows,
        }
    except Exception as e:
        print(f"Open-Meteo fetch failed for ({lat}, {lon}): {e}. Using fallback ET0.")
        return fallback


# --- Core calculation ------------------------------------------------------
def compute_water_requirement_geo(crop, lat, lon, stage='Vegetative',
                                  month=None, kc_override=None, days=5):
    """FAO-56 crop water requirement and net irrigation need over `days` for an
    arbitrary coordinate, using the ML Kc and ML ET0 models.

    Returns a dict with ETc (gross), net irrigation (after rainfall) in mm and
    in litres / cubic metres per hectare, the inputs used, and crop-month
    suitability info. Never hard-errors on suitability; the advisor can relay it."""
    if month is None:
        month = datetime.now().month
    month = int(month)

    kc, kc_source = predict.predict_kc(crop, stage, kc_override)  # ml_model or model_supplied
    w = get_weather_by_coords(lat, lon, days=days)

    etc_mm = round(w['et0_mm'] * kc, 2)                       # gross crop water need
    net_mm = round(max(etc_mm - w['rainfall_mm'], 0), 2)     # after effective rainfall

    is_suitable, suitability_msg, recommendation = validate_crop_month(crop, month)

    # 1 mm of depth over 1 hectare = 10 m3 = 10,000 litres.
    return {
        'crop': crop,
        'stage': stage,
        'month': month,
        'month_name': MONTH_NAMES[month - 1],
        'days': days,
        'etc_mm': etc_mm,
        'net_irrigation_mm': net_mm,
        'net_irrigation_litres_per_ha': round(net_mm * 10000, 2),
        'net_irrigation_cubic_meters_per_ha': round(net_mm * 10, 2),
        'daily_forecast': w.get('daily', []),
        'suitability': {
            'is_suitable': is_suitable,
            'message': suitability_msg,
            'recommendation': recommendation,
        },
        'inputs': {
            'kc': kc,
            'kc_source': kc_source,
            'et0_mm': w['et0_mm'],
            'rainfall_mm': w['rainfall_mm'],
            'temperature_c': w['temp_c'],
            'humidity_pct': w['humidity_pct'],
            'season': get_season_for_month(month),
            'data_source': w['source'],
        },
    }


# --- Crop-month suitability (unchanged agronomic calendar) ------------------
CROP_CALENDAR = {
    'Wheat':     {'months': [10, 11, 12, 1, 2, 3], 'sow': [10, 11], 'harvest': [3, 4], 'desc': 'Rabi crop, sown Oct-Nov, harvested Mar-Apr'},
    'Rice':      {'months': [6, 7, 8, 9, 10], 'sow': [6, 7], 'harvest': [9, 10], 'desc': 'Kharif crop, sown Jun-Jul, harvested Sep-Oct'},
    'Maize':     {'months': [6, 7, 8, 9, 10, 11, 12, 1, 2, 3], 'sow': [6, 7, 10, 11], 'harvest': [9, 10, 2, 3], 'desc': 'Grown in both Kharif and Rabi seasons'},
    'Sugarcane': {'months': [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1], 'sow': [2, 3, 6, 7, 10, 11], 'harvest': [10, 11, 12, 1, 2, 3], 'desc': 'Year-round crop'},
    'Barley':    {'months': [10, 11, 12, 1, 2, 3], 'sow': [10, 11], 'harvest': [3, 4], 'desc': 'Rabi crop, sown Oct-Nov, harvested Mar-Apr'},
    'Cotton':    {'months': [5, 6, 7, 8, 9, 10, 11, 12], 'sow': [5, 6, 7], 'harvest': [10, 11, 12], 'desc': 'Kharif crop, sown May-Jul, harvested Oct-Dec'},
    'Soybean':   {'months': [6, 7, 8, 9, 10], 'sow': [6, 7], 'harvest': [9, 10], 'desc': 'Kharif crop, sown Jun-Jul, harvested Sep-Oct'},
    'Groundnut': {'months': [6, 7, 8, 9, 10], 'sow': [6, 7], 'harvest': [9, 10], 'desc': 'Kharif crop, sown Jun-Jul, harvested Sep-Oct'},
    'Sorghum':   {'months': [6, 7, 8, 9, 10], 'sow': [6, 7], 'harvest': [9, 10], 'desc': 'Kharif crop, sown Jun-Jul, harvested Sep-Oct'},
    'Millet':    {'months': [6, 7, 8, 9, 10], 'sow': [6, 7], 'harvest': [9, 10], 'desc': 'Kharif crop, sown Jun-Jul, harvested Sep-Oct'},
    'Mustard':   {'months': [10, 11, 12, 1, 2, 3], 'sow': [10, 11], 'harvest': [2, 3], 'desc': 'Rabi crop, sown Oct-Nov, harvested Feb-Mar'},
    'Sunflower': {'months': [6, 7, 8, 9, 10, 11, 12, 1, 2, 3], 'sow': [6, 7, 10, 11], 'harvest': [9, 10, 2, 3], 'desc': 'Grown in both Kharif and Rabi seasons'},
    'Peanut':    {'months': [6, 7, 8, 9, 10], 'sow': [6, 7], 'harvest': [9, 10], 'desc': 'Kharif crop, sown Jun-Jul, harvested Sep-Oct'},
    'Chickpea':  {'months': [10, 11, 12, 1, 2, 3], 'sow': [10, 11], 'harvest': [2, 3], 'desc': 'Rabi crop, sown Oct-Nov, harvested Feb-Mar'},
    'Lentil':    {'months': [10, 11, 12, 1, 2, 3], 'sow': [10, 11], 'harvest': [2, 3], 'desc': 'Rabi crop, sown Oct-Nov, harvested Feb-Mar'},
    'Tomato':    {'months': [6, 7, 8, 9, 10, 11, 12, 1], 'sow': [6, 7, 10, 11], 'harvest': [9, 10, 1, 2], 'desc': 'Grown in Kharif and Rabi seasons'},
    'Onion':     {'months': [6, 7, 8, 9, 10, 11, 12, 1, 2], 'sow': [6, 7, 10, 11], 'harvest': [10, 11, 2, 3], 'desc': 'Kharif and Rabi crop'},
    'Potato':    {'months': [10, 11, 12, 1, 2], 'sow': [10, 11], 'harvest': [1, 2], 'desc': 'Rabi crop, sown Oct-Nov, harvested Jan-Feb'},
    'Cabbage':   {'months': [9, 10, 11, 12, 1, 2], 'sow': [9, 10], 'harvest': [12, 1, 2], 'desc': 'Cool-season Rabi crop'},
    'Pea':       {'months': [10, 11, 12, 1, 2], 'sow': [10, 11], 'harvest': [1, 2], 'desc': 'Rabi crop, sown Oct-Nov, harvested Jan-Feb'},
}

MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
               'August', 'September', 'October', 'November', 'December']


def validate_crop_month(crop, month):
    """Return (is_suitable, message, recommendation) for growing crop in month."""
    if crop not in CROP_CALENDAR:
        return True, None, "Crop calendar not available"
    info = CROP_CALENDAR[crop]
    month = int(month)

    if month in info['months']:
        if month in info['sow']:
            return True, None, f"Optimal sowing period for {crop} ({info['desc']})"
        if month in info['harvest']:
            return True, None, f"Harvest period for {crop} ({info['desc']})"
        return True, None, f"Suitable growing period for {crop} ({info['desc']})"

    next_month = next((m for m in info['months'] if m > month), info['months'][0])
    msg = f"{crop} cannot be grown in {MONTH_NAMES[month - 1]}"
    rec = f"Recommended: grow {crop} from {MONTH_NAMES[next_month - 1]} ({info['desc']})"
    return False, msg, rec
