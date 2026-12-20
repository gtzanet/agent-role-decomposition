"""Analytical queueing model of a service deployment, with Generalized Processor Sharing (GPS)."""

import numpy as np


class GPSModel:
    """M workflows of `chain` services each, placed on nodes that share their capacity.

    Tasks are numbered 0..n-1; task s belongs to workflow s // chain.

    nodes     node index of every service
    actions   replica choices of every service, e.g. [[1, 2, 3], [1, 2], ...]
    lam       arrival rate of every workflow (requests/s)
    f, delta  node frequency and per-replica overhead (op/s)
    L         task load (op per request)
    """

    def __init__(self, nodes, actions, lam, f, delta, L, chain=2):
        self.nodes = np.asarray(nodes)
        self.actions = [np.asarray(a, dtype=float) for a in actions]
        self.lam, self.f, self.delta, self.L = lam, f, delta, L
        self.n = len(nodes)
        self.workflow = np.arange(self.n) // chain
        self.M = self.n // chain
        self.sizes = [len(a) for a in actions]

    def profiles(self):
        """Every joint replica choice, one per row (the last task varies fastest)."""
        index = np.indices(self.sizes).reshape(self.n, -1)
        return np.stack([a[i] for a, i in zip(self.actions, index)], axis=1)

    def capacity(self, r):
        """Service capacities for replica profiles r, one profile per row.

        C_s = r_s (f - delta R) / (L R), where R is the total number of replicas on the node.
        """
        C = np.zeros(r.shape)
        for node in np.unique(self.nodes):
            on_node = self.nodes == node
            R = r[:, on_node].sum(axis=1, keepdims=True)
            f_eff = self.f - self.delta * R
            C[:, on_node] = np.where(f_eff > 0, r[:, on_node] * f_eff / (self.L * R), 0.0)
        return C

    def bottleneck(self, C):
        """Capacity of the slowest service of every workflow."""
        return np.stack([C[:, self.workflow == w].min(axis=1) for w in range(self.M)], axis=1)

    def success(self, C):
        """Workflow success rates 1 - D_w / lambda_w."""
        return np.minimum(1.0, self.bottleneck(C) / self.lam)

    def load_ratio(self, C):
        """Workflow KPI of the TIG, lambda_w / min C_s; NaN when a workflow has no capacity."""
        c = self.bottleneck(C)
        with np.errstate(divide="ignore"):
            return np.where(c > 0, self.lam / c, np.nan)


def span(y, axis):
    """max - min along `axis`, ignoring undefined (NaN) KPIs; 0 if all are undefined."""
    return np.nan_to_num(np.fmax.reduce(y, axis=axis) - np.fmin.reduce(y, axis=axis))
