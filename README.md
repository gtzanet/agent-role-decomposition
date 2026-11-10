# Agent Role Decomposition

Code and results for partitioning service-orchestration tasks among agents with a
Task Interaction Graph (TIG), evaluated by the Nash equilibria of the induced
multi-agent game (paper Sec. 4, thesis Ch. 5).

## Layout

| Path | What it is |
|:--|:--|
| `gps_model.py` | Analytical GPS queueing model (capacities, drops, utilisation) |
| `evaluate_equilibriums.py` | TIG construction (`TaskInteractionGraph`) and equilibrium utilities |
| `partitioning.py` | TIG and baseline partitioning strategies (`all_in_one`, `per_workflow`, `all_separate`, ...) |
| `equilibrium_analysis/generate_topology_dataset.py` | Generates the service-to-node topology datasets |
| `equilibrium_analysis/evaluate_topology_equilibriums.py` | Main experiment: pure-NE enumeration for every topology x load x partitioning |
| `equilibrium_analysis/plot_topology_equilibriums_results.ipynb` | Plots and tables of the main results |
| `equilibrium_analysis/config*.yaml`, `topologies/`, `results/` | Configs, topology datasets and results of the reported runs |
| `queueing_game_simulator.ipynb` | Failure example (two agents on a shared GPS node) and its figures |
| `results/queueing_game_p_stay_{0p2,1p0}/` | Failure-example runs |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Use the pinned versions: with a different numpy, a few TIG partitions of the binary-action
runs come out differently (e.g. single-node TIG worst-NE 0.782 instead of 0.791).

The failure example also needs the discrete-event simulator, cloned next to the notebook:

```bash
git clone https://github.com/gtzanet/workflow_simulator.git workflow_simulator
git -C workflow_simulator checkout f040a16   # version used for the results
```

## Reproducing the main results

All commands run from the repository root.

```bash
# 1. Topology datasets (deterministic, seed 42)
python equilibrium_analysis/generate_topology_dataset.py --m 1 5 --n 1 5 --services-per-wf 2 --max-topologies 20 --seed 42
python equilibrium_analysis/generate_topology_dataset.py --m 1 8 --n 1 1 --services-per-wf 2 --max-topologies 20 --seed 42

# 2. Equilibrium evaluation -> equilibrium_analysis/results/<config-derived name>/
#    (add --overwrite to replace an existing run)
T=equilibrium_analysis/topologies
python equilibrium_analysis/evaluate_topology_equilibriums.py --config equilibrium_analysis/config_multinode_binary.yaml  --topologies $T/topologies_M1-5_N1-5_S2_cap20_seed42.json
python equilibrium_analysis/evaluate_topology_equilibriums.py --config equilibrium_analysis/config.yaml                     --topologies $T/topologies_M1-8_N1-1_S2_cap20_seed42.json
python equilibrium_analysis/evaluate_topology_equilibriums.py --config equilibrium_analysis/config_multinode_ternary.yaml  --topologies $T/topologies_M1-5_N1-5_S2_cap20_seed42.json
python equilibrium_analysis/evaluate_topology_equilibriums.py --config equilibrium_analysis/config_singlenode_ternary.yaml --topologies $T/topologies_M1-8_N1-1_S2_cap20_seed42.json
```

| Run | Config | Results directory (`equilibrium_analysis/results/`) |
|:--|:--|:--|
| Multi-node, binary actions (paper / thesis) | `config_multinode_binary.yaml` | `M1-5_N1-5_S2_cap20_seed42_capfrac0.4-0.8-1.2_eq-drop_lat1500_adm1` |
| Single node, binary actions (paper / thesis) | `config.yaml` | `M1-8_N1-1_S2_cap20_seed42_capfrac0.4-0.8-1.2_eq-drop_lat1500_adm1` |
| Multi-node, ternary actions, fixed TIG | `config_multinode_ternary.yaml` | `..._adm1_A1-2-3_tig-abs_noshortcut` |
| Single node, ternary actions, fixed TIG | `config_singlenode_ternary.yaml` | `..._adm1_Mmax7_A1-2-3_tig-abs_res0.25_noshortcut` |

3. Plot: open `equilibrium_analysis/plot_topology_equilibriums_results.ipynb` (run it from
   `equilibrium_analysis/`), set `path` in the first cell to the results directory, and run all
   cells. It prints the grand averages and writes the figures (`topology_equilibriums_plots.pdf`,
   `grand_averages_side.pdf`, ...) next to the notebook.

## Reproducing the failure example

Run all cells of `queueing_game_simulator.ipynb` from the repository root. It simulates the
passive baseline and the two controlled runs (`P_STAY = 0.2` and `1.0`, seed 42) and writes
each run, including its figure `queueing_game_p_stay_<0p2|1p0>.pdf`, to
`results/queueing_game_p_stay_<0p2|1p0>/`.
