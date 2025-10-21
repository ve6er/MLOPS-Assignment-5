import pandas as pd
import yaml
from sklearn.feature_selection import VarianceThreshold
import os

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def feature_select():
    params = load_params()
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")

    selector = VarianceThreshold(threshold=params["feature_selection"]["variance_threshold"])
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test)

    X_train_sel = pd.DataFrame(X_train_sel)
    X_test_sel = pd.DataFrame(X_test_sel)

    X_train_sel.to_csv("data/processed/X_train_selected.csv", index=False)
    X_test_sel.to_csv("data/processed/X_test_selected.csv", index=False)
    print("feature selection is complete")

if __name__ == "__main__":
    feature_select()