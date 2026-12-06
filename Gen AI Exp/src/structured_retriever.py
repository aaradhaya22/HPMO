
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/hpmo_rag_reference.csv")


def load_reference_data():
    return pd.read_csv(DATA_PATH)


def structured_retrieval(query, k=5):

    df = load_reference_data()

    # Numeric features and their query weights
    numeric_features = {
        "nodes_req": 1,
        "processors_req": 1,
        "memory_req_gb": 1
    }

    distances = pd.DataFrame(index=df.index)
    active_features = []

    # Calculate normalized numerical distances
    for feature in numeric_features:

        query_value = query.get(feature)

        if query_value is None:
            continue

        feature_range = df[feature].max() - df[feature].min()

        if feature_range == 0:
            distances[feature] = 0
        else:
            distances[feature] = (
                (df[feature] - query_value).abs() / feature_range
            ).clip(upper=1)

        active_features.append(feature)

    # GPU requirement: binary matching
    gpu_required = query.get("gpu_required")

    if gpu_required is not None:
        gpu_available = df["gpus_requested"] > 0

        distances["gpu_match"] = (
            gpu_available != gpu_required
        ).astype(float)

        active_features.append("gpu_match")

    if not active_features:
        raise ValueError("No query features provided.")

    # Equal-weight average distance
    df["structured_distance"] = distances[active_features].mean(axis=1)

    # Retrieve top-k closest jobs
    results = df.nsmallest(k, "structured_distance")

    display_columns = [
        "job_id",
        "nodes_req",
        "processors_req",
        "memory_req_gb",
        "gpus_requested",
        "estimated_peak_gb",
        "state",
        "structured_distance"
    ]

    return results[display_columns]


if __name__ == "__main__":

    # Same workload description as Experiment A
    query = {
        "nodes_req": 1,
        "processors_req": 36,
        "memory_req_gb": 83.25,
        "gpu_required": False
    }

    print("\nEXPERIMENT B: STRUCTURED RETRIEVAL")
    print("-----------------------------------")
    print("Query:", query)

    results = structured_retrieval(query, k=5)

    print("\nTop 5 Retrieved Jobs:\n")
    print(results.to_string(index=False))
