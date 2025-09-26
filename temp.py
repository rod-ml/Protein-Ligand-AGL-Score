import pandas as pd
import os

try:
    df = pd.read_parquet("final_features.parquet")

    print(f"File is not empty. DataFrame shape: {df.shape}")

    print("\nHere's the data inside:")
    print(df.head())

except Exception as e:
    print(f"An error occured while reading the file: {e}")