import numpy as np
import pandas as pd
from pathlib import Path

from src.retriever import get_vector_store


# --------------------------------------------------
# 1. File paths and settings
# --------------------------------------------------

REFERENCE_PATH = Path("data/processed/hpmo_rag_reference.csv")
VALIDATION_PATH = Path("data/processed/hpmo_validation.csv")
RESULTS_PATH = Path("results/heldout_validation_results.txt")

TOP_K = 5


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

reference_df = pd.read_csv(REFERENCE_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

print("Reference jobs:", len(reference_df))
print("Validation jobs:", len(validation_df))


# --------------------------------------------------
# 3. Build a feature-only query
# --------------------------------------------------

def build_query(row):
    return f"""
HPC Job Characteristics:
Python Job: {row['python_job']}
Reframe Job: {row['reframe_job']}
Partition: {row['partition']}
Nodes Requested: {row['nodes_req']}
Processors Requested: {row['processors_req']}
Memory Requested: {row['memory_req_gb']} GB
Wallclock Requested: {row['wallclock_req']}
GPUs Requested: {row['gpus_requested']}
QoS: {row['qos']}
Day of Week: {row['day_of_week']}
Hour: {row['hour']}
Dataset Source: {row['dataset_source']}
"""


# --------------------------------------------------
# 4. Structured retrieval
#    Same scoring logic as Experiment B
# --------------------------------------------------

def structured_retrieval(query_row, k=5):

    df = reference_df.copy()

    distances = pd.DataFrame(index=df.index)
    active_features = []

    numeric_features = [
        "nodes_req",
        "processors_req",
        "memory_req_gb"
    ]

    for feature in numeric_features:

        query_value = query_row[feature]

        feature_range = (
            df[feature].max() - df[feature].min()
        )

        if feature_range == 0:
            distances[feature] = 0
        else:
            distances[feature] = (
                (df[feature] - query_value).abs()
                / feature_range
            ).clip(upper=1)

        active_features.append(feature)

    gpu_required = bool(query_row["gpus_requested"] > 0)
    gpu_available = df["gpus_requested"] > 0

    distances["gpu_match"] = (
        gpu_available != gpu_required
    ).astype(float)

    active_features.append("gpu_match")

    df["structured_distance"] = (
        distances[active_features].mean(axis=1)
    )

    return df.nsmallest(k, "structured_distance")


# --------------------------------------------------
# 5. Evaluation metrics
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    return mae, rmse


# --------------------------------------------------
# 6. Load semantic vector store ONCE
# --------------------------------------------------

print("\nLoading ChromaDB...")
vector_store = get_vector_store()

print(
    "Indexed reference documents:",
    vector_store._collection.count()
)


# --------------------------------------------------
# 7. Evaluate all validation jobs
# --------------------------------------------------

evaluation_results = []

global_median = reference_df["estimated_peak_gb"].median()

print("\nStarting held-out evaluation...\n")

for index, row in validation_df.iterrows():

    job_id = row["job_id"]
    actual = float(row["estimated_peak_gb"])

    query = build_query(row)

    # Experiment A: Semantic retrieval
    semantic_docs = vector_store.similarity_search(
        query,
        k=TOP_K
    )

    semantic_values = [
        float(doc.metadata["estimated_peak_gb"])
        for doc in semantic_docs
    ]

    semantic_ids = [
        str(doc.metadata["job_id"])
        for doc in semantic_docs
    ]

    semantic_prediction = float(np.median(semantic_values))

    # Experiment B: Structured retrieval
    structured_docs = structured_retrieval(
        row,
        k=TOP_K
    )

    structured_values = (
        structured_docs["estimated_peak_gb"].astype(float).tolist()
    )

    structured_ids = (
        structured_docs["job_id"].astype(str).tolist()
    )

    structured_prediction = float(
        np.median(structured_values)
    )

    # Store results
    evaluation_results.append({

        "job_id": job_id,

        "actual_estimated_peak_gb": actual,

        "semantic_prediction": semantic_prediction,
        "semantic_absolute_error": abs(
            actual - semantic_prediction
        ),
        "semantic_neighbors": ", ".join(semantic_ids),

        "structured_prediction": structured_prediction,
        "structured_absolute_error": abs(
            actual - structured_prediction
        ),
        "structured_neighbors": ", ".join(structured_ids),

        "global_median_baseline": global_median,
        "baseline_absolute_error": abs(
            actual - global_median
        )

    })

    print(f"Job {job_id}")
    print(f"  Actual proxy:       {actual:.4f} GB")
    print(f"  Semantic estimate:  {semantic_prediction:.4f} GB")
    print(f"  Structured estimate:{structured_prediction:.4f} GB")
    print()


# --------------------------------------------------
# 8. Calculate overall metrics
# --------------------------------------------------

results_df = pd.DataFrame(evaluation_results)

actual_values = results_df["actual_estimated_peak_gb"]

semantic_mae, semantic_rmse = calculate_metrics(
    actual_values,
    results_df["semantic_prediction"]
)

structured_mae, structured_rmse = calculate_metrics(
    actual_values,
    results_df["structured_prediction"]
)

baseline_mae, baseline_rmse = calculate_metrics(
    actual_values,
    results_df["global_median_baseline"]
)


# --------------------------------------------------
# 9. Display comparison
# --------------------------------------------------

print("\n======================================")
print("HELD-OUT VALIDATION RESULTS")
print("======================================")

print("Validation jobs:", len(results_df))
print("Top-K:", TOP_K)
print("Prediction method: Median of retrieved outcomes")

print("\nMAE:")
print(f"Semantic Retrieval:   {semantic_mae:.4f} GB")
print(f"Structured Retrieval: {structured_mae:.4f} GB")
print(f"Global Median:        {baseline_mae:.4f} GB")

print("\nRMSE:")
print(f"Semantic Retrieval:   {semantic_rmse:.4f} GB")
print(f"Structured Retrieval: {structured_rmse:.4f} GB")
print(f"Global Median:        {baseline_rmse:.4f} GB")


# --------------------------------------------------
# 10. Save detailed results to a text file
# --------------------------------------------------

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, "w", encoding="utf-8") as file:

    file.write("HPMO HELD-OUT VALIDATION RESULTS\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Reference jobs: {len(reference_df)}\n")
    file.write(f"Validation jobs: {len(validation_df)}\n")
    file.write(f"Top-K: {TOP_K}\n")
    file.write("Prediction method: Median of top-5 retrieved outcomes\n\n")

    file.write("OVERALL METRICS\n")
    file.write("-" * 50 + "\n")

    file.write("MAE:\n")
    file.write(f"Semantic Retrieval:   {semantic_mae:.4f} GB\n")
    file.write(f"Structured Retrieval: {structured_mae:.4f} GB\n")
    file.write(f"Global Median:        {baseline_mae:.4f} GB\n\n")

    file.write("RMSE:\n")
    file.write(f"Semantic Retrieval:   {semantic_rmse:.4f} GB\n")
    file.write(f"Structured Retrieval: {structured_rmse:.4f} GB\n")
    file.write(f"Global Median:        {baseline_rmse:.4f} GB\n\n")

    file.write("PER-JOB RESULTS\n")
    file.write("=" * 50 + "\n")

    for _, row in results_df.iterrows():

        file.write(f"\nJob ID: {row['job_id']}\n")
        file.write(f"Actual proxy: {row['actual_estimated_peak_gb']:.4f} GB\n")

        file.write(
            f"Semantic prediction: {row['semantic_prediction']:.4f} GB\n"
        )
        file.write(
            f"Semantic absolute error: {row['semantic_absolute_error']:.4f} GB\n"
        )
        file.write(f"Semantic neighbors: {row['semantic_neighbors']}\n")

        file.write(
            f"Structured prediction: {row['structured_prediction']:.4f} GB\n"
        )
        file.write(
            f"Structured absolute error: {row['structured_absolute_error']:.4f} GB\n"
        )
        file.write(f"Structured neighbors: {row['structured_neighbors']}\n")

        file.write(
            f"Global median baseline: {row['global_median_baseline']:.4f} GB\n"
        )
        file.write(
            f"Baseline absolute error: {row['baseline_absolute_error']:.4f} GB\n"
        )

        file.write("-" * 40 + "\n")

print("\nDetailed results saved to:")
print(RESULTS_PATH)