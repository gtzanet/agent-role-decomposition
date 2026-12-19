"""The game that a partition induces among its agents, and its pure Nash equilibria (Section 4.5)."""

import math

import numpy as np

from .partitioning import action_space, set_partitions

OBJECTIVES = ("capacity", "own_workflow", "common_interest")


class NashGame:
    """Evaluates partitions of one deployment by enumerating every joint replica choice.

    objective: the utility each agent maximizes (Eq. 6)
      capacity         mean capacity of its services
      own_workflow     mean success rate of the workflows it has a service in
      common_interest  the global utility J, the mean success rate of all workflows
    """

    def __init__(self, model, objective):
        assert objective in OBJECTIVES, objective
        self.model, self.objective = model, objective
        self.C = model.capacity(model.profiles())
        self.success = model.success(self.C)
        self.J = self.success.mean(axis=1)
        self._cache, self._best = {}, {}

    def utility(self, agent):
        if self.objective == "capacity":
            return self.C[:, agent].mean(axis=1)
        if self.objective == "own_workflow":
            return self.success[:, np.unique(self.model.workflow[agent])].mean(axis=1)
        return self.J

    def best_response(self, agent):
        """Mask of the joint choices where the agent cannot gain by changing its own replicas."""
        key = tuple(agent)
        if key not in self._best:
            u = self.utility(agent).reshape(self.model.sizes)
            self._best[key] = (u >= u.max(axis=key, keepdims=True)).ravel()
        return self._best[key]

    def evaluate(self, partition):
        """Worst and average equilibrium utility J, Price of Anarchy (None if the worst is 0)
        and the joint action space of the largest agent."""
        key = str(partition)
        if key not in self._cache:
            J = self.J[np.logical_and.reduce([self.best_response(agent) for agent in partition])]
            assert J.size, "no pure Nash equilibrium"
            worst = float(J.min())
            self._cache[key] = {
                "partition": partition,
                "equilibria": int(J.size),
                "worst": round(worst, 6),
                "average": round(float(J.mean()), 6),
                "poa": round(float(self.J.max()) / worst, 6) if worst > 0 else None,
                "action_space": action_space(self.model, partition),
            }
        return self._cache[key]

    def oracle(self, budgets):
        """Best partition under each budget by exhaustive search; ties go to smaller agents."""
        results = [self.evaluate(p) for p in set_partitions(list(range(self.model.n)))]
        return {str(c): max((r for r in results if r["action_space"] <= c),
                            key=lambda r: (r["worst"], -r["action_space"], -len(r["partition"])))
                for c in budgets}


def relative_space(result, model_sizes):
    """Action space of the largest agent as a fraction of the centralized one."""
    return result["action_space"] / math.prod(model_sizes)
