"""Shared by the notebooks: results as tables, and the look of the figures."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import PAPER

SETTINGS = {"uniform": "Uniform action sets {1,2,3}", "heterogeneous": "Heterogeneous action sets {2,3,4}"}
OBJECTIVES = {"capacity": "Capacity\n(node-local)", "own-workflow": "B: own\nworkflow",
              "common-interest": "D: common\ninterest"}
STRATEGIES = {  # label and colour; the order is the plotting order
    "tig": ("TIG-GM (ours)", "#2a78d6"),
    "all_in_one": ("all_in_one", "#eb6834"),
    "per_workflow": ("per_workflow", "#1baf7a"),
    "all_separate": ("all_separate", "#eda100"),
    "dmpc": ("DMPC", "#ee7fac"),
    "per_node": ("per_node", "#6a4ce2"),
    "coalitional": ("coalitional", "#ec4647"),
    "dmpc_projected": ("DMPC (projected)", "#008a17"),
}
HATCH = {"tig": "///"}

STYLE = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5f5e5a", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "hatch.color": "white", "hatch.linewidth": 0.8, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
}


def table(experiments, results):
    """One row per case and result. `results(record)` yields (labels, result) pairs of a record."""
    rows = []
    for exp in experiments:
        setting, objective = exp.config["name"].split("-", 1)
        for r in exp.load():
            case = {"setting": setting, "objective": objective, "seed": exp.seed,
                    **{k: r[k] for k in ("M", "N", "topology", "load")}}
            for labels, x in results(r):
                rows.append({**case, **labels, "worst": x["worst"], "average": x.get("average"),
                             "poa": x.get("poa"), "space": x["action_space"] / math.prod(r["sizes"]),
                             "partition": str(x["partition"])})
    return pd.DataFrame(rows).astype({"poa": float})


def save(fig, name):
    path = PAPER / "figures" / f"{name}.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})


def bootstrap_interval(values, rng, samples=4000):
    """95% confidence interval of the mean."""
    means = rng.choice(values, size=(samples, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])
