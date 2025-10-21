import pandas as pd
import joblib
import yaml
import json
from sklearn.metrics import accuracy_score, classification_report
import os

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def evaluate_model():
    params = load_params()

    X_test = pd.read_csv("data/processed/X_test_selected.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")

    model = joblib.load(params["model_evaluation"]["model_output_path"])
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    os.makedirs("reports", exist_ok=True)
    with open(params["model_evaluation"]["metrics_output_path"], "w") as f:
        json.dump({"accuracy": acc, "report": report}, f, indent=4)

    print(f"model accuracy: {acc:.4f}")

if __name__ == "__main__":
    evaluate_model()
