import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def preprocess_data():
    params = load_params()
    df = pd.read_csv(params["data_ingestion"]["raw_data_path"])
    os.makedirs("data/processed", exist_ok=True)

    # Drop unnecessary columns and handle missing values
    df = df.dropna()

    # Separate features and target
    X = df.drop(columns=["class"])
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["data_preprocessing"]["test_size"],
        random_state=params["data_preprocessing"]["random_state"]
    )

    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
    print("data preprocessing is complete")

if __name__ == "__main__":
    preprocess_data()
