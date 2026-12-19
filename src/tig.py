"""Task Interaction Graph: pairwise interaction of the tasks' effects on the KPIs (Section 4.3)."""

import math

import numpy as np

from .gps_model import span

TOLERANCE = 1e-9  # interactions below this fraction of the largest KPI are floating-point residue


class TaskInteractionGraph:
    """Builds the weight matrix W of the TIG, exactly or from sampled backgrounds."""

    def __init__(self, model):
        self.model = model

    def exact(self):
        """W from the full joint action space."""
        m = self.model
        y = m.load_ratio(m.capacity(m.profiles())).reshape(*m.sizes, m.M)

        def v(*tasks):
            """Expected KPI span of a coalition over the choices of all other tasks."""
            t = np.moveaxis(y, tasks, range(len(tasks)))
            return span(t.reshape(math.prod(m.sizes[i] for i in tasks), -1, m.M), axis=0).mean(axis=0)

        single = [v(i) for i in range(m.n)]
        I = np.zeros((m.n, m.n, m.M))
        for i in range(m.n):
            for j in range(i + 1, m.n):
                I[i, j] = I[j, i] = v(i, j) - single[i] - single[j]
        return self._weights(I, np.nanmax(y, initial=0.0))

    def sampled(self, K, seed=0):
        """Estimate of W from K random backgrounds per pair (all of them if there are at most K)."""
        m = self.model
        rng = np.random.default_rng(seed)
        I = np.zeros((m.n, m.n, m.M))
        largest = 0.0
        for i in range(m.n):
            for j in range(i + 1, m.n):
                others = [k for k in range(m.n) if k not in (i, j)]
                if K >= math.prod(m.sizes[k] for k in others):
                    grid = np.meshgrid(*[m.actions[k] for k in others], indexing="ij")
                    b = np.stack([g.ravel() for g in grid], axis=1) if others else np.zeros((1, 0))
                else:
                    b = np.stack([rng.choice(m.actions[k], size=K) for k in others], axis=1)
                r = np.empty((len(b), m.sizes[i], m.sizes[j], m.n))
                r[..., others] = b[:, None, None, :]
                r[..., i] = m.actions[i][None, :, None]
                r[..., j] = m.actions[j][None, None, :]
                y = m.load_ratio(m.capacity(r.reshape(-1, m.n))).reshape(*r.shape[:3], m.M)
                largest = max(largest, np.nanmax(y, initial=0.0))
                I[i, j] = I[j, i] = (span(y, (1, 2)) - span(y, 1).mean(axis=1) - span(y, 2).mean(axis=1)).mean(axis=0)
        return self._weights(I, largest)

    @staticmethod
    def _weights(I, largest_kpi):
        """|I| averaged over the KPIs, cleaned of residue and normalized by its largest entry."""
        W = np.abs(I).mean(axis=2)
        W[W < TOLERANCE * largest_kpi] = 0.0
        if W.max() > 0:
            W = W / W.max()
        return np.round(W, 12)  # equal weights stay equal, so ties in the partitioning are stable
