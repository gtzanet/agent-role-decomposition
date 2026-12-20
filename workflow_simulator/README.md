# Workflow simulator (fixed copy)

Discrete-event simulator of workflows that run on services sharing the CPU of their nodes. Agents can
change the replicas of each service while it runs.

Taken from https://github.com/gtzanet/workflow_simulator at commit `f040a16` (10 November 2026) and kept
here so that results stay reproducible. Development continues in that repository.

Add this folder to the Python path to use it:

```python
import sys
sys.path.insert(0, "workflow_simulator")

from simulator.application import Application
from simulator.infrastructure import Node
from simulator.simulation import Simulation
```

An agent is any function that receives a service and its metrics at every evaluation interval and returns
the number of replicas, or None to keep it. For a complete example, see `FailureExample` in `paper/experiments.py`.
