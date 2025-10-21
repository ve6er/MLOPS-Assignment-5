import pandas as pd
import joblib
import yaml
from sklearn.neighbors import KNeighborsClassifier
import os

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def train_model():
    params = load_params()

    X_train = pd.read_csv("data/processed/X_train_selected.csv")
    y_train = pd.read_csv("data/processed/y_train.csv")

    model_params = params["model_training"]

    model = KNeighborsClassifier(
        n_neighbors=model_params["n_neighbors"],
        weights=model_params["weights"],
        algorithm=model_params["algorithm"]
    )

    model.fit(X_train, y_train.values.ravel())

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, params["model_evaluation"]["model_output_path"])
    print("the model has been trained and is saved")

if __name__ == "__main__":
    train_model()
