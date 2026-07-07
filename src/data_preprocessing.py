import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

TARGET = "Exited"
LEAKY_COLUMN = "Complain" #99.5% correlation with target
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLUMNS = ["Geography", "Gender", "Card Type"]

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

def drop_unnecessary_columns(df: pd.DataFrame, drop_cols=None) -> pd.DataFrame:
    df = df.copy()
    
    if drop_cols is not None:
        cols = drop_cols
    else:
        cols = DROP_COLUMNS
    
    cols_present = [c for c in cols if c in df.columns]
    return df.drop(columns=cols_present)

def encode_categorical_features(df: pd.DataFrame, categorical_columns=None) -> pd.DataFrame:
    df = df.copy()
    
    if categorical_columns is not None:
        cat_cols = categorical_columns
    else:
        cat_cols = CATEGORICAL_COLUMNS
    
    cat_cols_present = [c for c in cat_cols if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=FALSE)

    return df
