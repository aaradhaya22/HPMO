from abc import ABC, abstractmethod


class AllocationPolicy(ABC):
    """
    Base interface for all memory allocation policies.

    Every allocation algorithm used by the simulator
    must implement the allocate() method.
    """

    @abstractmethod
    def allocate(self, job, context=None):
        """
        Decide how much memory should be allocated to a job.

        Parameters
        ----------
        job : Job
            The HPC job being evaluated.

        context : dict, optional
            Additional information that a policy may need.

        Returns
        -------
        float
            Allocated memory in GB.
        """
        pass