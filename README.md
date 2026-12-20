# Interaction-Aware Agent Role Decomposition

Decides which agent controls which services in a distributed deployment.

Service-orchestration tasks (how many replicas each service runs) are divided among agents with a
**Task Interaction Graph (TIG)**, which measures how strongly the tasks interfere. Tasks that interact
strongly go to the same agent, optionally under a limit on each agent's action space. Any division can
be evaluated by the pure Nash equilibria of the game that its agents play.

## Example

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```python
from RoleDecomposition.game import NashGame
from RoleDecomposition.gps_model import GPSModel
from RoleDecomposition.partitioning import all_separate, greedy_modularity
from RoleDecomposition.tig import TaskInteractionGraph

# Two workflows of two services each; services 0 and 2 run on node 0, services 1 and 3 on node 1.
model = GPSModel(nodes=[0, 1, 0, 1], actions=[[1, 2, 3]] * 4, lam=80,
                 f=1_400_000, delta=150_000, L=7_000)

W = TaskInteractionGraph(model).exact()  # or .sampled(K=16) for many tasks
agents = greedy_modularity(W)            # with a budget: greedy_modularity(W, model.sizes, c_max=9)
print(agents)                            # [[0, 2], [1, 3]]

game = NashGame(model, objective="capacity")
print(game.evaluate(agents)["worst"])               # 0.982143
print(game.evaluate(all_separate(model))["worst"])  # 0.714286
```

`worst` is the mean success rate of the workflows in the worst equilibrium.

## Layout

| Path | Content |
|:--|:--|
| `RoleDecomposition/gps_model.py` | Queueing model: service capacities and workflow KPIs |
| `RoleDecomposition/tig.py` | Task Interaction Graph, exact and sampled |
| `RoleDecomposition/partitioning.py` | Greedy modularity, with or without a budget, and simple partitions |
| `RoleDecomposition/game.py` | Nash equilibria, Price of Anarchy and the best possible partition |
| `RoleDecomposition/dmpc.py`, `RoleDecomposition/coalitional.py` | Other decomposition methods, for comparison |
| `workflow_simulator/` | Discrete-event simulator, for running agents on a deployment (fixed copy) |
| `paper/` | Experiments of the paper that introduces the method (manuscript under review) |

To reproduce the experiments, follow [paper/REPRODUCE.md](paper/REPRODUCE.md). The results are archived
with version 1.0.0 of the code on Zenodo: [10.5281/zenodo.25448172](https://doi.org/10.5281/zenodo.25448172).

## License

MIT, see `LICENSE`. To cite this work, see `CITATION.cff`.
