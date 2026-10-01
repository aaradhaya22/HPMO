import os
import random
import numpy as np
import pandas as pd


# Reproducibility
random.seed(42)
np.random.seed(42)


OUTPUT_PATH = "data/synthetic/jobs.csv"
NUM_JOBS = 100


APPLICATIONS = [
    "simulation",
    "matrix_multiplication",
    "data_processing",
    "machine_learning",
    "scientific_computing",
]

PARTITIONS = [
    "short",
    "medium",
    "long",
]


def generate_jobs(num_jobs):
    jobs = []

    for job_id in range(1, num_jobs + 1):

        application = random.choice(APPLICATIONS)
        partition = random.choice(PARTITIONS)

        cpu_count = random.choice([2, 4, 8, 16])

        # User's requested memory
        requested_memory = random.choice([
            4, 8, 12, 16, 24, 32, 48, 64
        ])

        # Generate actual memory usage.
        # It is related to the requested memory but includes variation.
        usage_factor = np.random.normal(0.75, 0.15)

        actual_memory = requested_memory * usage_factor

        # Keep actual memory realistic
        actual_memory = max(1.0, actual_memory)

        # Historical statistics for the job/application
        historical_avg = actual_memory * np.random.normal(0.95, 0.08)

        historical_std = abs(
            actual_memory * np.random.normal(0.12, 0.04)
        )

        jobs.append({
            "job_id": job_id,
            "application": application,
            "partition": partition,
            "cpu_count": cpu_count,
            "requested_memory_gb": round(requested_memory, 2),
            "actual_memory_gb": round(actual_memory, 2),
            "historical_avg_memory_gb": round(historical_avg, 2),
            "historical_std_memory_gb": round(historical_std, 2),
        })

    return pd.DataFrame(jobs)


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    df = generate_jobs(NUM_JOBS)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated {len(df)} synthetic HPC jobs.")
    print(f"Saved to: {OUTPUT_PATH}")
    print()
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()