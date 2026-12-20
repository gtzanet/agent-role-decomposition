# Interaction-Aware Agent Role Decomposition

Code and experiment configurations of the paper *Interaction-Aware Agent Role Decomposition for
Decentralized Service Orchestration* (I. Tzanettis, A. Zafeiropoulos, S. Papavassiliou; manuscript
under review).

Service-orchestration tasks (how many replicas each service runs) are divided among agents with a
**Task Interaction Graph (TIG)**, which measures how strongly the tasks interfere. Each division is
evaluated by the pure Nash equilibria of the game that its agents play.

## Layout

| Path | Content |
|:--|:--|
| `src/gps_model.py` | GPS queueing model: service capacities and workflow KPIs |
| `src/tig.py` | Task Interaction Graph, exact and sampled |
| `src/partitioning.py` | Greedy modularity, with or without a per-agent budget, and the simple baselines |
| `src/dmpc.py`, `src/coalitional.py` | Baselines from the literature |
| `src/game.py` | Nash equilibria, Price of Anarchy and the oracle |
| `src/topologies.py` | Sampling of service placements and action sets |
| `src/experiments.py` | One class per experiment |
| `src/analysis.py` | Helpers shared by the notebooks |
| `configs/<experiment>/` | One file per configuration; each lists its seeds |
| `run_<experiment>.py` | Runs an experiment |
| `notebooks/<experiment>.ipynb` | Generates the figures and tables of the paper |

## Use

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_comparison.py --config configs/comparison/uniform-capacity.yaml --seed 42
```

This runs one instance, in about a minute on eight cores, and writes it to
`results/comparison_uniform-capacity_seed42/`. From Python, an instance is an object:

```python
from src.experiments import ComparisonExperiment

exp = ComparisonExperiment.from_file("configs/comparison/uniform-capacity.yaml", seed=42)
exp.run()
records = exp.load()      # one record per topology and load level
```

The results are not stored here. To reproduce every figure and table of the paper, follow
[REPRODUCE.md](REPRODUCE.md).

## License

MIT, see `LICENSE`. To cite this work, see `CITATION.cff`.
