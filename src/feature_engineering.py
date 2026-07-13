import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def add_engineered_features(df: pd.DataFrame) ->pd.DataFrame:
    df = df.copy()

    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"]+1)

    df["IsZeroBalance"] = (df["Balance"] == 0).astype(int)
    
    df["AgeGroup"] = pd.cut(
                            df["Age"], 
                            bins=[0,25,35,45,55,65,100],
                            labels=["18-25", "26-35", "36-45","46-55", "56-65", "65+"]
                            ).astype(str)
    
    df["InactiveWithManyProducts"] = (
                                    (df["IsActiveMember"] ==0) & (df["NumOfProducts"] >= 2)
                                    ).astype(int)
    
    return df
    
def get_feature_lists(df: pd.DataFrame):
    target = "Exited"
    numeric_features = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_features = df.select_dtypes(include=["object", "string"]).columns.tolist()

    if target in numeric_features:
        numeric_features.remove(target)
    if target in categorical_features:
        categorical_features.remove(target)

    return numeric_features, categorical_features

def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
        )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))
        ]
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor
    
