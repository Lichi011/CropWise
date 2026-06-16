"""
generate_kc_data.py - build the Kc training dataset from the FAO-56 crop table.

Turns CROP_TABLE (crop_data.py) into a labeled set: one row per crop per UI
growth stage, with agronomic features (category, plant height, stage index) and
the FAO-56 Kc as the label. train_kc.py fits a model on this.

Output: ml/data/kc_train.csv
"""

import os
import pandas as pd

from ml.crop_data import CROP_TABLE, STAGE_ORDER, STAGE_TO_IDX, kc_label

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'kc_train.csv')


def main():
    rows = []
    for crop, info in CROP_TABLE.items():
        for stage in STAGE_ORDER:
            rows.append({
                'crop': crop,
                'category': info['category'],
                'height_m': info['height_m'],
                'stage_idx': STAGE_TO_IDX[stage],
                'kc': kc_label(crop, stage),
            })
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows ({df['crop'].nunique()} crops x {len(STAGE_ORDER)} stages) -> {OUT}")


if __name__ == '__main__':
    main()
