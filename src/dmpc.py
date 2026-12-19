"""DMPC baseline: input-output community detection for distributed model predictive control.

Adapted from Tang and Daoutidis (J. Process Control, 2018) and Wang et al. (AIChE J., 2023).
Tasks are linked to workflow KPIs by their first-order sensitivity: the KPI span a task achieves
alone, averaged over the choices of all other tasks.
"""

import numpy as np

from .gps_model import span
from .partitioning import greedy_modularity, ordered


class DMPC:
    def __init__(self, model):
        self.model = model

    def sensitivity(self):
        """Task x KPI sensitivities, each KPI scaled to a maximum of 1."""
        m = self.model
        y = m.load_ratio(m.capacity(m.profiles())).reshape(*m.sizes, m.M)
        S = np.array([span(np.moveaxis(y, i, 0).reshape(m.sizes[i], -1, m.M), axis=0).mean(axis=0)
                      for i in range(m.n)])
        S = np.round(np.divide(S, S.max(axis=0), out=np.zeros_like(S), where=S.max(axis=0) > 0), 12)
        S[S < 1e-9] = 0.0
        return S

    def bipartite(self):
        """Modularity on the task-KPI graph; the KPI vertices are then dropped."""
        S, n = self.sensitivity(), self.model.n
        graph = np.block([[np.zeros((n, n)), S], [S.T, np.zeros((self.model.M,) * 2)]])
        groups = [[i for i in g if i < n] for g in greedy_modularity(graph)]
        return ordered(g for g in groups if g)

    def projected_graph(self):
        """Cosine similarity between the sensitivity vectors of the tasks."""
        S = self.sensitivity()
        norm = np.linalg.norm(S, axis=1, keepdims=True)
        unit = np.divide(S, norm, out=np.zeros_like(S), where=norm > 0)
        similarity = unit @ unit.T
        np.fill_diagonal(similarity, 0.0)
        similarity[similarity < 1e-9] = 0.0
        return similarity
