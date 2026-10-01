import os
import sys

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from simulator.workload.loader import WorkloadLoader
from simulator.core.simulator import Simulator
from simulator.evaluation.metrics import calculate_metrics
from simulator.policies.baseline.user_request import UserRequestPolicy


DATA_PATH = "data/synthetic/jobs_with_predictions.csv"


def main():
    # Load workload
    loader = WorkloadLoader(DATA_PATH)
    jobs = loader.load()

    print(f"Loaded {len(jobs)} jobs.")

    # Select allocation policy
    policy = UserRequestPolicy()

    # Run simulation
    simulator = Simulator(policy)
    results = simulator.run(jobs)

    # Evaluate simulation results
    metrics = calculate_metrics(results)

    print()
    print("=== User Request Baseline ===")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.2f}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()