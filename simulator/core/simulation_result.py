from dataclasses import dataclass


@dataclass
class SimulationResult:
    """
    Stores the outcome of simulating a single HPC job.
    """

    job_id: int

    requested_memory_gb: float
    predicted_memory_gb: float | None

    allocated_memory_gb: float
    actual_memory_gb: float

    success: bool
    wasted_memory_gb: float
    under_allocated_memory_gb: float