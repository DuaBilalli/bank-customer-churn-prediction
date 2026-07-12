import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

TARGET = "Exited"
LEAKY_COLUMN = "Complain" #99.5% correlation with target
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", LEAKY_COLUMN]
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
    
    cat_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in cat_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode()[0])

    df = df.drop_duplicates()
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
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=False)

    return df

def train_test_split_data(df: pd.DataFrame, target: str = TARGET, test_size: float = 0.2, seed: int = 42):
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    return X_train, X_test, y_train, y_test
 
 
def prepare_data(raw_path: str, test_size: float = 0.2, seed: int = 42, encode: bool = False):
    df = load_raw_data(raw_path)
    df = basic_clean(df)
    df = drop_unnecessary_columns(df)

    if encode:
        df = encode_categorical_features(df)
    X_train, X_test, y_train, y_test = train_test_split_data(
        df, target=TARGET, test_size=test_size, seed=seed
    )

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data("data/raw/Customer-Churn-Records.csv")
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("Columns after preprocessing:", list(X_train.columns))
    print("Churn rate (train):", y_train.mean().round(4))
    print("Churn rate (test):", y_test.mean().round(4))
 
