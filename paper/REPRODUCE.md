# Reproducing the results of the paper

This folder holds everything specific to the paper *Interaction-Aware Agent Role Decomposition for
Decentralized Service Orchestration* (I. Tzanettis, A. Zafeiropoulos, S. Papavassiliou; manuscript
under review). The method itself is in `RoleDecomposition/`.

The results are generated from the config files and seeds in `configs/`, in under an hour on a laptop
with eight cores. Our results are archived on Zenodo
([10.5281/zenodo.25448172](https://doi.org/10.5281/zenodo.25448172)): to skip step 2, extract
`results.zip` in the root of the repository.

| Path | Content |
|:--|:--|
| `configs/<experiment>/` | One file per configuration; each lists its seeds |
| `run_<experiment>.py` | Runs an experiment |
| `notebooks/<experiment>.ipynb` | Generates the figures and tables |
| `experiments.py` | One class per experiment |
| `topologies.py` | Sampling of service placements and action sets |
| `analysis.py` | Helpers shared by the notebooks |

## 1. Set up

Python 3.12 is required.

```bash
git clone https://github.com/gtzanet/agent-role-decomposition.git
cd agent-role-decomposition
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Keep the pinned versions. Another numpy version can resolve ties between equally good partitions
differently and change a few results slightly.

The failure example (Figure 4) runs in the discrete-event simulator, included in `workflow_simulator/`.

## 2. Run the experiments

All commands and paths from here on are relative to this folder (`cd paper`). Each command runs every
config of the experiment with all its seeds.

| Command | Instances | Time |
|:--|:--|:--|
| `python run_failure_example.py` | 2 configs, seed 42 | 10 s |
| `python run_comparison.py` | 6 configs × 5 seeds | 20 min |
| `python run_budget.py` | 6 configs × 5 seeds | 15 min |
| `python run_runtime.py` | 1 config | 11 min |

Run `run_runtime.py` alone on an idle machine, because it measures time. The others use all cores but
one; change this with `--workers`.

Each instance writes `results/<expid>/`, for example `results/comparison_uniform-capacity_seed42/`,
with its `config.yaml` and `results.json.gz`. If a run is interrupted, repeat the command: finished
instances are skipped. Add `--overwrite` to run them again.

To run a single instance:

```bash
python run_comparison.py --config configs/comparison/uniform-capacity.yaml --seed 42
```

From Python, an instance is an object:

```python
from experiments import ComparisonExperiment

exp = ComparisonExperiment.from_file("configs/comparison/uniform-capacity.yaml", seed=42)
exp.run()
records = exp.load()      # one record per topology and load level
```

## 3. Generate the figures and tables

Each notebook reads all instances of its experiment. Open it and run all cells, or run it from the
command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/comparison.ipynb
```

| Notebook | Needs | In the paper |
|:--|:--|:--|
| `failure_example.ipynb` | `run_failure_example.py` | Figure 4 |
| `comparison.ipynb` | `run_comparison.py` | Figures 5, 6 and A1; Tables 2 and A1; numbers in Sections 5.3, 5.4 and 5.6 |
| `budget.ipynb` | `run_budget.py` and `run_comparison.py` | Figure 7; Table A2; numbers in Section 5.5 |
| `runtime.ipynb` | `run_runtime.py` | Timings in Section 5.6 |

Figures are written to `figures/`; tables and numbers are shown in the notebook. The notebooks are
saved with the output of our runs, for comparison.

## 4. What to expect

- **Comparison and budget:** the same config and seed always give the same result file.
- **Timings** depend on the machine. The coalitional baseline is also faster here than in the paper
  (about 1 s instead of 24 s for 12 tasks), because this version reuses each agent's best responses
  across groupings. Its partitions are the same.
- **Figure 4:** the runs here are fully seeded, unlike the one in the manuscript, so the curves
  differ in detail. The behaviour is the same: latency grows without bound when the agents react, and
  stays low when the replicas are fixed.

## Configs

`configs/comparison/` and `configs/budget/` have one file for each combination of action sets
(`uniform`: 1–3 replicas per service; `heterogeneous`: up to 2, 3 or 4, drawn per service) and agent
objective (`capacity`, `own-workflow`, `common-interest`). Each file lists its seeds, load levels,
topology sampling and system parameters.
