import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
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
    