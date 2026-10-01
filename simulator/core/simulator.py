from simulator.core.job import Job
from simulator.core.result_calculator import calculate_result
from simulator.core.simulation_result import SimulationResult
from simulator.policies.interface import AllocationPolicy


class Simulator:
    """
    Core simulation engine for evaluating memory allocation policies.

    The simulator is independent of any specific allocation algorithm.
    """

    def __init__(self, policy: AllocationPolicy):
        self.policy = policy

    def run_job(self, job: Job, context=None) -> SimulationResult:
        """
        Simulate a single job using the configured allocation policy.
        """

        allocated_memory = self.policy.allocate(
            job,
            context
        )

        return calculate_result(
            job,
            allocated_memory
        )

    def run(
        self,
        jobs: list[Job],
        context=None
    ) -> list[SimulationResult]:
        """
        Run the complete workload using the configured policy.
        """

        results = []

        for job in jobs:
            result = self.run_job(
                job,
                context
            )

            results.append(result)

        return results