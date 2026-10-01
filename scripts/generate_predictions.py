import os
import numpy as np
import pandas as pd


# Reproducibility
np.random.seed(42)


# Project root = one level above the scripts folder
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "synthetic",
    "jobs.csv"
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "synthetic",
    "jobs_with_predictions.csv"
)


def generate_predictions(df):
    """
    Generate synthetic memory predictions.

    The predictions are intentionally imperfect so that
    the simulator can later test under-allocation and
    memory wastage.
    """

    predictions = []

    for _, job in df.iterrows():

        actual_memory = job["actual_memory_gb"]

        # Prediction error.
        # Mean = 0 means predictions are centered around
        # the actual memory, while the standard deviation
        # controls how inaccurate the predictor is.
        error = np.random.normal(
            loc=0,
            scale=actual_memory * 0.15
        )

        predicted_memory = actual_memory + error

        # Memory prediction cannot be zero or negative.
        predicted_memory = max(0.5, predicted_memory)

        predictions.append(round(predicted_memory, 2))

    result = df.copy()

    result["predicted_memory_gb"] = predictions

    return result


def main():

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    result = generate_predictions(df)

    result.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated predictions for {len(result)} jobs.")
    print(f"Saved to: {OUTPUT_PATH}")
    print()

    print(
        result[
            [
                "job_id",
                "requested_memory_gb",
                "actual_memory_gb",
                "predicted_memory_gb",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()