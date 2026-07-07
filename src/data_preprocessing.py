import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

TARGET = "Exited"
LEAKY_COLUMN = "Complain" #99.5% correlation with target
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    
    cat_cols = df.select_dtypes(include=["object"]).columns
    for c in cat_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode()[0])

    df.drop_duplicates()
    return df