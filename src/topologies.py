"""Random service-to-node placements (Section 5.2)."""

import itertools
import random

CHAIN = 2  # services per workflow


def sample_topologies(seed, workflows=5, nodes=5, per_pair=20):
    """Placements for every (M, N) pair: all of them if at most `per_pair` exist, else a random sample.

    Yields (M, N, index, placement), where placement[s] is the node of service s.
    """
    for M in range(1, workflows + 1):
        for N in range(1, nodes + 1):
            n = CHAIN * M
            if N ** n <= per_pair:
                placements = list(itertools.product(range(N), repeat=n))
            else:
                rng = random.Random(seed)
                placements = []
                while len(placements) < per_pair:
                    p = tuple(rng.choice(range(N)) for _ in range(n))
                    if p not in placements:
                        placements.append(p)
            for index, placement in enumerate(placements):
                yield M, N, index, placement


def action_sets(actions, M, N, placement):
    """Replica choices per service: {1..k}, with k = `actions`, or drawn from it if it is a list.

    The draw depends only on the topology, so all load levels and seeds share it.
    """
    n = len(placement)
    if isinstance(actions, int):
        sizes = [actions] * n
    else:
        name = ",".join(f"w{s // CHAIN}_s{s % CHAIN}:n{node}" for s, node in enumerate(placement))
        sizes = [random.Random(f"0|{M}|{N}|{name}|{s}").choice(actions) for s in range(n)]
    return [list(range(1, k + 1)) for k in sizes]
