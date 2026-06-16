"""
generate_et0_data.py - build the ET0 training dataset from Open-Meteo's archive.

We pull several years of daily weather for a spread of Indian locations (different
climate zones) and, alongside the weather features, the archive's own FAO-56
Penman-Monteith ET0 (`et0_fao_evapotranspiration`). That ET0 is the LABEL: the
model learns to reproduce Penman-Monteith from ordinary forecast variables, so at
runtime we only need the plain weather forecast - not the API's ET0.

Features (also available from the *forecast* API, so train/predict match):
    temp_max, temp_min, temp_mean, rh_max, rh_min, wind_max, radiation_sum
Label:
    et0  (mm/day)

Output: ml/data/et0_train.csv
"""

import os
import time
import requests
import pandas as pd

# Diverse climate zones: arid NW, humid coastal, high rainfall NE, semi-arid
# Deccan, cold high-altitude, etc. More variety -> a more general ET0 model.
LOCATIONS = [
    ('Nashik', 19.99, 73.79),
    ('New Delhi', 28.61, 77.21),
    ('Jaipur', 26.91, 75.79),       # arid
    ('Chennai', 13.08, 80.27),      # humid coastal
    ('Bengaluru', 12.97, 77.59),
    ('Kolkata', 22.57, 88.36),
    ('Guwahati', 26.14, 91.74),     # high rainfall
    ('Ahmedabad', 23.03, 72.58),
    ('Ludhiana', 30.90, 75.85),
    ('Hyderabad', 17.38, 78.49),
    ('Thiruvananthapuram', 8.52, 76.94),
    ('Leh', 34.15, 77.58),          # cold, high altitude
    ('Bhopal', 23.26, 77.41),
]

START_DATE = '2022-01-01'
END_DATE = '2023-12-31'

DAILY_VARS = [
    'temperature_2m_max', 'temperature_2m_min',
    'relative_humidity_2m_max', 'relative_humidity_2m_min',
    'wind_speed_10m_max', 'shortwave_radiation_sum',
    'et0_fao_evapotranspiration',
]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'et0_train.csv')


def fetch_location(name, lat, lon):
    resp = requests.get(
        'https://archive-api.open-meteo.com/v1/archive',
        params={
            'latitude': lat, 'longitude': lon,
            'start_date': START_DATE, 'end_date': END_DATE,
            'daily': ','.join(DAILY_VARS),
            'timezone': 'Asia/Kolkata',
        },
        timeout=60,
    )
    resp.raise_for_status()
    d = resp.json().get('daily', {})
    df = pd.DataFrame({
        'temp_max': d['temperature_2m_max'],
        'temp_min': d['temperature_2m_min'],
        'rh_max': d['relative_humidity_2m_max'],
        'rh_min': d['relative_humidity_2m_min'],
        'wind_max': d['wind_speed_10m_max'],
        'radiation_sum': d['shortwave_radiation_sum'],
        'et0': d['et0_fao_evapotranspiration'],
    })
    df['location'] = name
    return df


def main():
    frames = []
    for name, lat, lon in LOCATIONS:
        try:
            df = fetch_location(name, lat, lon)
            print(f"  {name:20s} {len(df):5d} rows")
            frames.append(df)
        except Exception as e:
            print(f"  {name:20s} FAILED: {e}")
        time.sleep(1)  # be polite to the free API

    data = pd.concat(frames, ignore_index=True)
    data['temp_mean'] = (data['temp_max'] + data['temp_min']) / 2
    data = data.dropna(subset=['et0'])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    data.to_csv(OUT, index=False)
    print(f"\nSaved {len(data)} rows -> {OUT}")


if __name__ == '__main__':
    main()
