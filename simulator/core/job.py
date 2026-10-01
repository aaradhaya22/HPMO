from dataclasses import dataclass


@dataclass
class Job:
    """
    Represents a single HPC job in the simulator.
    """

    job_id: int
    application: str
    partition: str
    cpu_count: int

    requested_memory_gb: float
    actual_memory_gb: float

    historical_avg_memory_gb: float
    historical_std_memory_gb: float

    predicted_memory_gb: float | None = None