import os
import pandas as pd

from simulator.core.job import Job


class WorkloadLoader:
    """
    Loads HPC workload data from a CSV file
    and converts each row into a Job object.
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path

    def load(self) -> list[Job]:
        """
        Load the CSV file and return a list of Job objects.
        """

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Workload file not found: {self.csv_path}"
            )

        df = pd.read_csv(self.csv_path)

        jobs = []

        for _, row in df.iterrows():
            job = Job(
                job_id=int(row["job_id"]),
                application=row["application"],
                partition=row["partition"],
                cpu_count=int(row["cpu_count"]),
                requested_memory_gb=float(row["requested_memory_gb"]),
                actual_memory_gb=float(row["actual_memory_gb"]),
                historical_avg_memory_gb=float(
                    row["historical_avg_memory_gb"]
                ),
                historical_std_memory_gb=float(
                    row["historical_std_memory_gb"]
                ),
                predicted_memory_gb=float(
                    row["predicted_memory_gb"]
                ),
            )

            jobs.append(job)

        return jobs