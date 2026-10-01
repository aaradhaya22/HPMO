from simulator.core.simulation_result import SimulationResult


def calculate_metrics(results: list[SimulationResult]) -> dict:
    """
    Calculate evaluation metrics from simulation results.

    The same metrics are used for every allocation policy
    to ensure a fair comparison.
    """

    total_jobs = len(results)

    if total_jobs == 0:
        return {
            "total_jobs": 0,
            "successful_jobs": 0,
            "failed_jobs": 0,
            "failure_rate": 0.0,
            "total_wasted_memory_gb": 0.0,
            "total_under_allocated_memory_gb": 0.0,
            "average_wasted_memory_gb": 0.0,
            "average_under_allocated_memory_gb": 0.0,
        }

    successful_jobs = sum(
        result.success
        for result in results
    )

    failed_jobs = total_jobs - successful_jobs

    total_wasted_memory = sum(
        result.wasted_memory_gb
        for result in results
    )

    total_under_allocated_memory = sum(
        result.under_allocated_memory_gb
        for result in results
    )

    return {
        "total_jobs": total_jobs,
        "successful_jobs": successful_jobs,
        "failed_jobs": failed_jobs,
        "failure_rate": failed_jobs / total_jobs,
        "total_wasted_memory_gb": round(
            total_wasted_memory,
            2
        ),
        "total_under_allocated_memory_gb": round(
            total_under_allocated_memory,
            2
        ),
        "average_wasted_memory_gb": round(
            total_wasted_memory / total_jobs,
            2
        ),
        "average_under_allocated_memory_gb": round(
            total_under_allocated_memory / total_jobs,
            2
        ),
    }