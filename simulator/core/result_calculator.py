from simulator.core.job import Job
from simulator.core.simulation_result import SimulationResult


def calculate_result(job: Job, allocated_memory_gb: float) -> SimulationResult:
    """
    Calculate the outcome of allocating memory to a single job.
    """

    actual_memory = job.actual_memory_gb

    # Job succeeds when allocated memory is enough
    # to satisfy the actual memory requirement.
    success = allocated_memory_gb >= actual_memory

    # Memory that was allocated but not actually used.
    wasted_memory = max(
        0.0,
        allocated_memory_gb - actual_memory
    )

    # Memory required by the job but not allocated.
    under_allocated_memory = max(
        0.0,
        actual_memory - allocated_memory_gb
    )

    return SimulationResult(
        job_id=job.job_id,
        requested_memory_gb=job.requested_memory_gb,
        predicted_memory_gb=job.predicted_memory_gb,
        allocated_memory_gb=allocated_memory_gb,
        actual_memory_gb=actual_memory,
        success=success,
        wasted_memory_gb=round(wasted_memory, 2),
        under_allocated_memory_gb=round(under_allocated_memory, 2),
    )