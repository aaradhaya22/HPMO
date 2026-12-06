
import pandas as pd

DATA_PATH = "data/processed/hpmo_rag_reference.csv"

df = pd.read_csv(DATA_PATH)

numeric_columns = [
    "nodes_req",
    "processors_req",
    "memory_req_gb",
    "gpus_requested"
]

print("\n========== DATASET OVERVIEW ==========")

print("Total records:", len(df))
print("Unique jobs:", df["job_id"].nunique())

print("\n========== NUMERICAL DISTRIBUTION ==========")

print(
    df[numeric_columns].describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
    ).round(2)
)

print("\n========== UNIQUE VALUES ==========")

for column in numeric_columns:
    print(f"\n{column}:")
    print(df[column].value_counts().sort_index().to_string())

print("\n========== CATEGORICAL DISTRIBUTION ==========")

for column in ["partition", "qos", "dataset_source", "state"]:
    print(f"\n{column}:")
    print(df[column].value_counts().to_string())
