import os
import sys
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__)))
from feature_engineering import add_engineered_features
from data_preprocessing import DROP_COLUMNS, TARGET, encode_categorical_features
 

def prepare_new_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols_to_drop = [c for c in DROP_COLUMNS + [TARGET] if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    df = encode_categorical_features(df)
    df = add_engineered_features(df)
    return df
