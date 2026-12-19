"""Coalitional-control baseline: the link game.

Adapted from Fele et al. (IEEE Control Syst. Mag., 2017) and Muros et al. (IEEE Access, 2018).
The players are links between tasks that share a node or a workflow. A set of links is worth the
worst-equilibrium utility of the partition formed by its connected components.
"""

import networkx as nx
import numpy as np

from .partitioning import ordered


class CoalitionalGame:
    """game: a NashGame; orderings: random link orderings used to estimate the Shapley values."""

    def __init__(self, game, orderings=50, seed=0):
        self.game, self.orderings, self.seed = game, orderings, seed
        m = game.model
        self.links = [(a, b) for a in range(m.n) for b in range(a + 1, m.n)
                      if m.nodes[a] == m.nodes[b] or m.workflow[a] == m.workflow[b]]

    def value(self, links):
        graph = nx.Graph(links)
        graph.add_nodes_from(range(self.game.model.n))
        return self.game.evaluate(ordered(nx.connected_components(graph)))["worst"]

    def graph(self):
        """Task graph weighted by the (non-negative) Shapley values of the links."""
        rng = np.random.default_rng(self.seed)
        phi = np.zeros(len(self.links))
        for _ in range(self.orderings):
            active, previous = [], self.value([])
            for k in rng.permutation(len(self.links)):
                active.append(self.links[k])
                current = self.value(active)
                phi[k] += current - previous
                previous = current
        W = np.zeros((self.game.model.n,) * 2)
        for (a, b), p in zip(self.links, phi / self.orderings):
            W[a, b] = W[b, a] = p if p >= 1e-12 else 0.0
        return W
