"""Experiments. One object is one instance: a config file and a seed.

    exp = ComparisonExperiment.from_file("configs/comparison/uniform-capacity.yaml", seed=42)
    exp.run()     # evaluates every case and writes results/<expid>/
    exp.load()    # reads the stored results
"""

import argparse
import gzip
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))  # makes RoleDecomposition importable without installing it

from RoleDecomposition import partitioning
from RoleDecomposition.coalitional import CoalitionalGame
from RoleDecomposition.dmpc import DMPC
from RoleDecomposition.game import NashGame
from RoleDecomposition.gps_model import GPSModel
from RoleDecomposition.partitioning import greedy_modularity
from RoleDecomposition.tig import TaskInteractionGraph
from topologies import CHAIN, action_sets, sample_topologies


class Experiment:
    """Base class: a subclass defines its cases and how one case is evaluated."""

    kind = None      # experiment name: folder in configs/ and prefix of the expid
    parallel = True  # evaluate cases in parallel processes

    def __init__(self, config, seed, results=PAPER / "results"):
        self.config, self.seed = config, seed
        self.expid = f"{self.kind}_{config['name']}_seed{seed}"
        self.path = Path(results) / self.expid

    @classmethod
    def from_file(cls, path, seed):
        return cls(yaml.safe_load(Path(path).read_text()), seed)

    @classmethod
    def all(cls):
        """Every instance: all configs of the experiment, with all their seeds."""
        configs = [yaml.safe_load(p.read_text()) for p in sorted((PAPER / "configs" / cls.kind).glob("*.yaml"))]
        return [cls(config, seed) for config in configs for seed in config["seeds"]]

    def cases(self):
        raise NotImplementedError

    def evaluate(self, case):
        raise NotImplementedError

    def run(self, workers=None):
        cases = list(self.cases())
        if self.parallel:
            with ProcessPoolExecutor(workers or max(1, os.cpu_count() - 1)) as pool:
                records = list(pool.map(self.evaluate, cases, chunksize=4))
        else:
            records = [self.evaluate(case) for case in cases]
        self.save(records)
        return records

    def save(self, records):
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "config.yaml").write_text(yaml.safe_dump({**self.config, "seeds": [self.seed]}, sort_keys=False))
        text = json.dumps(records, separators=(",", ":"))
        (self.path / "results.json.gz").write_bytes(gzip.compress(text.encode(), mtime=0))

    def load(self):
        return json.loads(gzip.decompress((self.path / "results.json.gz").read_bytes()))

    def done(self):
        return (self.path / "results.json.gz").exists()


class TopologyExperiment(Experiment):
    """Common part of the experiments over sampled topologies x load levels."""

    def cases(self):
        for M, N, index, placement in sample_topologies(self.seed, **self.config["topologies"]):
            for load in self.config["loads"]:
                yield {"M": M, "N": N, "topology": index, "placement": placement, "load": load}

    def game(self, case):
        """The deployment of a case, as the game its agents play."""
        c, M, N = self.config, case["M"], case["N"]
        f, L = c["node_frequency"], c["task_load"]
        lam = case["load"] * (N * f) / (M * CHAIN * L)  # offered load as a fraction of the capacity
        model = GPSModel(case["placement"], action_sets(c["actions"], M, N, case["placement"]),
                         lam, f, c["replica_overhead"], L, CHAIN)
        return NashGame(model, c["objective"])


class ComparisonExperiment(TopologyExperiment):
    """Partitioning strategies without a budget."""

    kind = "comparison"

    def evaluate(self, case):
        game = self.game(case)
        m, dmpc, tig = game.model, DMPC(game.model), TaskInteractionGraph(game.model)
        partitions = {
            "all_in_one": partitioning.all_in_one(m),
            "all_separate": partitioning.all_separate(m),
            "per_workflow": partitioning.per_workflow(m),
            "per_node": partitioning.per_node(m),
            "dmpc": dmpc.bipartite(),
            "dmpc_projected": greedy_modularity(dmpc.projected_graph()),
            "coalitional": greedy_modularity(CoalitionalGame(game, self.config["link_orderings"]).graph()),
            "tig": greedy_modularity(tig.exact()),
            "tig_sampled": greedy_modularity(tig.sampled(self.config["sampled_backgrounds"])),
        }
        return {**case, "sizes": m.sizes, "strategies": {k: game.evaluate(p) for k, p in partitions.items()}}


class BudgetExperiment(TopologyExperiment):
    """Strategies under a per-agent action-space budget C_max, and the oracle."""

    kind = "budget"

    def evaluate(self, case):
        game = self.game(case)
        m, budgets = game.model, [float(c) for c in self.config["budgets"]]
        graphs = {
            "tig": TaskInteractionGraph(m).exact(),
            "dmpc_projected": DMPC(m).projected_graph(),
            "coalitional": CoalitionalGame(game, self.config["link_orderings"]).graph(),
        }
        record = {**case, "sizes": m.sizes, "per_node": game.evaluate(partitioning.per_node(m))}
        for name, W in graphs.items():
            record[name] = {str(c): game.evaluate(greedy_modularity(W, m.sizes, c)) for c in budgets}
        if case["M"] <= self.config["oracle_max_workflows"]:
            record["oracle"] = game.oracle(budgets)
        return record


class RuntimeExperiment(Experiment):
    """Time to build and partition each graph against the number of tasks. Run on an idle machine."""

    kind = "runtime"
    parallel = False

    def cases(self):
        for step, sweeps in self.config["steps"].items():
            for actions, workflows in sweeps.items():
                for M in workflows:
                    yield {"step": step, "actions": actions, "tasks": CHAIN * M}

    def evaluate(self, case):
        c, M = self.config, case["tasks"] // CHAIN
        N = max(1, -(-case["tasks"] // 3))  # about three services per node
        rng = random.Random(self.seed + 1000 * M)
        placement = [rng.randrange(N) for _ in range(case["tasks"])]
        lam = c["load"] * N * c["node_frequency"] / (case["tasks"] * c["task_load"])
        model = GPSModel(placement, action_sets(case["actions"], M, N, placement), lam,
                         c["node_frequency"], c["replica_overhead"], c["task_load"], CHAIN)
        tig = TaskInteractionGraph(model)
        build = {
            "tig_exact": tig.exact,
            "tig_sampled": lambda: tig.sampled(c["sampled_backgrounds"]),
            "coalitional": lambda: CoalitionalGame(NashGame(model, "capacity"), c["link_orderings"]).graph(),
        }[case["step"]]
        repeats = c["repeats"] if case["tasks"] <= 100 else 1
        seconds, W = self.timed(build, repeats)
        return {**case, "seconds": seconds, "partitioning_seconds": self.timed(lambda: greedy_modularity(W), repeats)[0]}

    @staticmethod
    def timed(function, repeats):
        """Median time of the calls, and the result of the last one."""
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            result = function()
            times.append(time.perf_counter() - start)
        return float(np.median(times)), result


class FailureExample(Experiment):
    """Two independent agents on one shared node, in the discrete-event simulator.

    Needs github.com/gtzanet/workflow_simulator (commit f040a16) cloned into the repository root.
    """

    kind = "failure_example"
    parallel = False

    def cases(self):
        yield self.config

    def choose_replicas(self, lam, current, others):
        """Keep the replicas with probability p_stay, else take the fewest that can serve lam."""
        c = self.config
        if lam == 0 or np.random.uniform() < c["p_stay"]:
            return current
        for r in range(1, c["max_replicas"] + 1):
            total = r + others
            speed = max(c["node_frequency"] - c["replica_overhead"] * total, 0.0) / total
            if r * (speed / c["task_load"]) > lam:
                return r
        return c["max_replicas"]

    def evaluate(self, c):
        sys.path.insert(0, str(ROOT / "workflow_simulator"))
        from simulator.application import Application
        from simulator.infrastructure import Node
        from simulator.simulation import Simulation

        random.seed(self.seed)  # the simulator draws from both generators
        np.random.seed(self.seed)
        services = range(len(c["arrival_rates"]))
        app = Application(topology={"n_services": len(services), "workflows": [
            {"id": s, "root_service": s, "edges": [], "lam": c["arrival_rates"][s]} for s in services]})
        node = Node(id=0, cpu=1, ram=8, freq=c["node_frequency"], thread_cpu_overhead=c["replica_overhead"])
        app.deploy_services({s: node for s in services})
        for s in services:
            app.services[s].threads = 1
        sim = Simulation(apps=[app], units=[], iterations=c["events"], eval_interval=c["decision_interval"],
                         timeout=1e6)
        series, seen = [], set()

        def on_eval(s, service, accumulated, instant):
            if (round(clock[0], 6), s) in seen:
                return None
            seen.add((round(clock[0], 6), s))
            replicas = [x["cpu"] for x in instant["services"]]
            choice = self.choose_replicas(accumulated["services"][s]["arrival_rate"], replicas[s],
                                          sum(replicas) - replicas[s])
            series.append({"t": clock[0], "service": s, "replicas": choice,
                           "latency_ms": accumulated["workflows"]["e2e_latencies"][s] * 1000})
            return choice

        clock, forward = [0.0], sim.forward  # time of the last completed event

        def timed_forward(event):
            forward(event)
            clock[0] = sim.t

        sim.forward = timed_forward
        sim.run(agents={s: on_eval for s in services})
        return series


def main(experiment):
    """Command line of the run_*.py scripts."""
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument("--config", help="config file; default: every config of the experiment")
    parser.add_argument("--seed", type=int, help="one seed; default: every seed of the config")
    parser.add_argument("--workers", type=int, help="parallel processes; default: all cores but one")
    parser.add_argument("--overwrite", action="store_true", help="repeat instances that already have results")
    args = parser.parse_args()
    if args.config:
        seeds = yaml.safe_load(Path(args.config).read_text())["seeds"] if args.seed is None else [args.seed]
        instances = [experiment.from_file(args.config, seed) for seed in seeds]
    else:
        instances = [e for e in experiment.all() if args.seed in (None, e.seed)]
    for exp in instances:
        if exp.done() and not args.overwrite:
            print(f"{exp.expid}: already done")
            continue
        start = time.time()
        exp.run(args.workers)
        print(f"{exp.expid}: {time.time() - start:.0f} s", flush=True)
