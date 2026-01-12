import pandas as pd
from sklearn.datasets import load_diabetes
import yaml
import os
from logger import get_logger

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

def load_and_process_data():
    logger = get_logger(config["logging"]["log_file"])
    logger.info("Starting data ingestion...")

    # Load dataset
    data = load_diabetes(as_frame=True)
    df = data.frame   # ✅ Correct: this is the actual DataFrame

    # Ensure directories exist
    os.makedirs(os.path.dirname(config["data"]["raw_path"]), exist_ok=True)
    os.makedirs(os.path.dirname(config["data"]["processed_path"]), exist_ok=True)

    # Save raw data
    df.to_csv(config["data"]["raw_path"], index=False)
    logger.info("Raw data saved.")

    # Simple preprocessing (copy for now)
    df_processed = df.copy()
    df_processed.to_csv(config["data"]["processed_path"], index=False)
    logger.info("Processed data saved.")

    print("Data ingestion completed")

if __name__ == "__main__":
    load_and_process_data()