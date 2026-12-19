"""Partitions of the tasks among agents. A partition is a list of task lists, one per agent."""

import math

import networkx as nx
import numpy as np
from networkx.algorithms.community import greedy_modularity_communities


def all_in_one(model):
    return [list(range(model.n))]


def all_separate(model):
    return [[s] for s in range(model.n)]


def per_workflow(model):
    return _group_by(model.workflow)


def per_node(model):
    return _group_by(model.nodes)


def _group_by(labels):
    return ordered([np.flatnonzero(labels == x).tolist() for x in np.unique(labels)])


def ordered(groups):
    """Canonical form: sorted tasks, agents sorted by their first task."""
    return sorted(sorted(int(s) for s in g) for g in groups)


def action_space(model, partition):
    """Joint action space of the largest agent."""
    return max(math.prod(model.sizes[s] for s in agent) for agent in partition)


def greedy_modularity(W, sizes=None, c_max=math.inf):
    """Greedy modularity maximization (Clauset-Newman-Moore) on the weighted graph W.

    With a budget c_max, merges that would give an agent a joint action space above c_max are
    skipped; sizes are the action-set sizes of the tasks (Section 4.4).
    """
    if W.sum() == 0:
        return [[i] for i in range(len(W))]
    if c_max == math.inf:
        return ordered(greedy_modularity_communities(nx.from_numpy_array(W), weight="weight"))

    groups = {i: [i] for i in range(len(W))}
    space = dict(enumerate(sizes))
    degree = dict(enumerate(W.sum(axis=1)))
    m = W.sum() / 2
    while True:
        best = None
        for a in groups:
            for b in groups:
                if a >= b or space[a] * space[b] > c_max:
                    continue
                w = W[np.ix_(groups[a], groups[b])].sum()
                if w > 0:
                    gain = round(w / m - degree[a] * degree[b] / (2 * m * m), 12)
                    if best is None or gain > best[0]:
                        best = gain, a, b
        if best is None or best[0] < 0:
            return ordered(groups.values())
        _, a, b = best
        groups[a] = sorted(groups[a] + groups.pop(b))
        space[a] *= space.pop(b)
        degree[a] += degree.pop(b)


def set_partitions(items):
    """Every partition of a list of tasks."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p
