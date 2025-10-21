import pandas as pd
import os
import yaml

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def ingest_data():
    params = load_params()
    raw_path = params["data_ingestion"]["raw_data_path"]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)

    df = pd.read_csv(raw_path)  
    df.to_csv(raw_path, index=False)
    print(f"the data has been saved to {raw_path}")

if __name__ == "__main__":
    ingest_data()
