import os
import sys
import argparse
import pandas as pd
import joblib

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


def predict_churn(model_path: str, input_csv: str) -> pd.DataFrame:
    threshold = 0.5
    model = joblib.load(model_path)
    raw_df = pd.read_csv(input_csv)

    ids = raw_df["CustomerId"] if "CustomerId" in raw_df.columns else raw_df.index
    surnames = raw_df["Surname"] if "Surname" in raw_df.columns else None

    X_new = prepare_new_data(raw_df)
    expected_columns = model.named_steps["preprocessor"].feature_names_in_

    for column in expected_columns:
        if column not in X_new.columns:
            X_new[column] = 0

    X_new = X_new[expected_columns]
    probas = model.predict_proba(X_new)[:, 1]
    preds = (probas >= threshold).astype(int)

    result = pd.DataFrame({
        "CustomerId": ids,
        "ChurnProbability": probas.round(4),
        "ChurnPrediction": preds
    })

    if surnames is not None:
        result.insert(1, "Surname", surnames)

    return result


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    parser = argparse.ArgumentParser(description="Predict churn probability for customers")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="models/best_model.pkl")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    result = predict_churn(args.model, args.input)
    print(result.head(20).to_string(index=False))

    if args.output:
        result.to_csv(args.output, index=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
