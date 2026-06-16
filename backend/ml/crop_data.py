"""
crop_data.py - single source of truth for crops used to TRAIN the Kc model.

The old system looked Kc up directly from this table at runtime. Now this table
is only the *training data source*: generate_kc_data.py turns it into a labeled
dataset, train_kc.py fits a model on it, and at runtime agro.py asks the trained
model for Kc (see ml/predict.py). Each crop carries agronomic features
(category, typical plant height) so the model can generalise by crop type rather
than memorising a lookup.

Kc values: FAO Irrigation & Drainage Paper 56, Table 12 (ini / mid / end).
"""

# crop -> {category, height_m, kc: {ini, mid, end}}
CROP_TABLE = {
    'Wheat':     {'category': 'cereal',    'height_m': 1.0,  'kc': {'ini': 0.30, 'mid': 1.15, 'end': 0.40}},
    'Rice':      {'category': 'cereal',    'height_m': 1.0,  'kc': {'ini': 1.05, 'mid': 1.20, 'end': 0.75}},
    'Maize':     {'category': 'cereal',    'height_m': 2.0,  'kc': {'ini': 0.30, 'mid': 1.20, 'end': 0.35}},
    'Barley':    {'category': 'cereal',    'height_m': 1.0,  'kc': {'ini': 0.30, 'mid': 1.15, 'end': 0.25}},
    'Sorghum':   {'category': 'cereal',    'height_m': 1.5,  'kc': {'ini': 0.30, 'mid': 1.05, 'end': 0.55}},
    'Millet':    {'category': 'cereal',    'height_m': 1.5,  'kc': {'ini': 0.30, 'mid': 1.00, 'end': 0.30}},
    'Sugarcane': {'category': 'sugar',     'height_m': 3.0,  'kc': {'ini': 0.40, 'mid': 1.25, 'end': 0.75}},
    'Cotton':    {'category': 'fiber',     'height_m': 1.35, 'kc': {'ini': 0.35, 'mid': 1.18, 'end': 0.60}},
    'Soybean':   {'category': 'legume',    'height_m': 0.8,  'kc': {'ini': 0.40, 'mid': 1.15, 'end': 0.50}},
    'Groundnut': {'category': 'legume',    'height_m': 0.4,  'kc': {'ini': 0.40, 'mid': 1.15, 'end': 0.60}},
    'Peanut':    {'category': 'legume',    'height_m': 0.4,  'kc': {'ini': 0.40, 'mid': 1.15, 'end': 0.60}},
    'Chickpea':  {'category': 'legume',    'height_m': 0.4,  'kc': {'ini': 0.40, 'mid': 1.00, 'end': 0.35}},
    'Lentil':    {'category': 'legume',    'height_m': 0.5,  'kc': {'ini': 0.40, 'mid': 1.10, 'end': 0.30}},
    'Mustard':   {'category': 'oilseed',   'height_m': 0.6,  'kc': {'ini': 0.35, 'mid': 1.10, 'end': 0.35}},
    'Sunflower': {'category': 'oilseed',   'height_m': 2.0,  'kc': {'ini': 0.35, 'mid': 1.10, 'end': 0.35}},
    # Extra crops (FAO-56 Table 12) to enrich the training set / categories.
    'Tomato':    {'category': 'vegetable', 'height_m': 0.6,  'kc': {'ini': 0.60, 'mid': 1.15, 'end': 0.80}},
    'Onion':     {'category': 'vegetable', 'height_m': 0.4,  'kc': {'ini': 0.70, 'mid': 1.05, 'end': 0.75}},
    'Potato':    {'category': 'vegetable', 'height_m': 0.6,  'kc': {'ini': 0.50, 'mid': 1.15, 'end': 0.75}},
    'Cabbage':   {'category': 'vegetable', 'height_m': 0.4,  'kc': {'ini': 0.70, 'mid': 1.05, 'end': 0.95}},
    'Pea':       {'category': 'legume',    'height_m': 0.5,  'kc': {'ini': 0.50, 'mid': 1.15, 'end': 1.10}},
}

# The four UI growth stages, mapped to an ordinal index and the FAO-56 Kc point.
# 'Vegetative' (crop-development phase) sits between ini and mid -> we label it
# with the mean of ini and mid ('dev').
STAGE_ORDER = ['Germination', 'Vegetative', 'Flowering', 'Maturity']
STAGE_TO_IDX = {name: i for i, name in enumerate(STAGE_ORDER)}
STAGE_TO_POINT = {
    'Germination': 'ini',
    'Vegetative': 'dev',   # interpolated
    'Flowering': 'mid',
    'Maturity': 'end',
}

# Stable lists so train and predict agree on one-hot ordering.
CATEGORIES = sorted({c['category'] for c in CROP_TABLE.values()})
CROP_NAMES = sorted(CROP_TABLE.keys())


def kc_label(crop, stage):
    """The Kc training label for a crop at a UI stage (dev = mean of ini/mid)."""
    kc = CROP_TABLE[crop]['kc']
    point = STAGE_TO_POINT[stage]
    if point == 'dev':
        return round((kc['ini'] + kc['mid']) / 2, 3)
    return kc[point]


def list_crops():
    """All crops known to the Kc model."""
    return list(CROP_TABLE.keys())
