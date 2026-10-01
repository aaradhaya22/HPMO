from simulator.policies.interface import AllocationPolicy


class UserRequestPolicy(AllocationPolicy):
    """
    Baseline policy that allocates exactly the memory
    requested by the user.
    """

    def allocate(self, job, context=None):
        return job.requested_memory_gb