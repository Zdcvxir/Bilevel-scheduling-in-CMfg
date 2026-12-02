# QG-DPBB

QG-DPBB is an exact algorithm for bilevel order scheduling. A platform assigns
orders to production windows to minimize fixed service fees and processing-time
charges. Each manufacturer chooses processing modes and an order sequence to
minimize position-dependent energy consumption. Equal-energy responses are
resolved by minimizing processing time.

The repository provides the QG-DPBB implementation, a Gurobi comparison solver,
and one 100-order example.

## Quick start

Use Python 3.11 or later. QG-DPBB uses the Python standard library. From the
repository directory, run

```bash
python run_example.py
```

In VS Code, open `run_example.py` and use **Run Python File**. Both entry points
locate the bundled instance relative to the source directory, so the working
directory can differ from the repository directory.

The default time limit is 60 seconds. To set a longer budget and save the full
allocation and schedule, run

```bash
python run_example.py --time-limit 7200 --output outputs/qg_dpbb.json
```

To solve a custom instance, use

```bash
python run_example.py --instance path/to/instance.json --time-limit 60
```

## Gurobi comparison

Install the optional dependency and configure a valid Gurobi license

```bash
python -m pip install -e ".[gurobi]"
python gurobi.py --time-limit 60 --output outputs/gurobi.json
```

The release was checked with Python 3.12 and Gurobi 11.0.2. The 100-order model
requires a license that permits its model size. Gurobi installation and license setup are documented at
[Gurobi Support](https://support.gurobi.com/).

`gurobi.py` contains an assignment MILP and exact follower MILPs. A callback
checks candidate allocations, adds conditional energy cuts, and submits
certified follower schedules to the master model. Each follower is solved in
two phases, first minimizing energy and then processing time at the optimal
energy. The master and followers share the overall time budget. Gurobi uses one
thread, seed 0, and zero relative and absolute MIP gaps.

Objective and constraint comments refer to the equation numbers in the
*Bilevel scheduling* manuscript dated 11 November 2026. Auxiliary constraints
and callback cuts carry separate explanations. The header of `gurobi.py`
describes the correspondence between the manuscript and the implemented model.

For a comparison, use the same input and time limit for both commands. The
reported elapsed time includes each solver's initialization and search. Model
construction and Gurobi environment setup also consume the Gurobi budget.

## Algorithm

Orders of equal quantity are represented by their multiplicities. The upper
level uses an exact DP over the remaining quantity-group counts. Candidate
allocations are generated with prefix B&B pruning. A second, relaxed DP over
total job quantity precomputes response-based cost lower bounds for these
transitions.

The lower level uses grouped B&B with the U1 fractional-knapsack upper bound.
Integer arithmetic preserves the energy-first, time-second response rule.
Initial allocations use cyclic window orderings, descending-quantity first-fit
construction, and bounded move/swap improvement.

| File | Role |
| --- | --- |
| `qg_dpbb/solver.py` | Overall solution procedure and optimality status |
| `qg_dpbb/upper.py` | Exact count-state DP |
| `qg_dpbb/bounds.py` | Cost bounds, auxiliary DP and prefix pruning |
| `qg_dpbb/initial.py` | Initial allocation construction and improvement |
| `qg_dpbb/lower.py` | Exact grouped follower B&B |
| `qg_dpbb/lower_bounds.py` | Energy calculations, group interactions and U1 |
| `qg_dpbb/responses.py` | Certified follower responses and incumbent management |
| `qg_dpbb/model.py` | Instance, window and response definitions |
| `qg_dpbb/config.py` | Solver limits and initialization budget |
| `qg_dpbb/schedule.py` | Schedule reconstruction and validation |
| `qg_dpbb/cli.py` | Shared single-instance command line |
| `gurobi.py` | Gurobi master model, follower models and callback |

## Example and input format

`examples/instance_100.json` contains instance `N100-D-28-I01`, selected by
lexicographic identifier order among the largest instances in the study.
It has 100 orders, 1,564 jobs, and three production windows. Each window has
length 1,800 and deterioration coefficient 0.05.

| Window | Fast / slow time per job | Fast / slow energy per job | Fixed fee | Time rate |
| --- | --- | --- | --- | --- |
| 0 | 2 / 4 | 12 / 5 | 40 | 3 |
| 1 | 3 / 6 | 10 / 4 | 60 | 2 |
| 2 | 3 / 5 | 14 / 6 | 80 | 2 |

The JSON fields are

| Field | Meaning |
| --- | --- |
| `name` | Instance identifier |
| `quantities` | Positive integer job quantity of each order |
| `windows` | List of window parameter objects |
| `manufacturers` | Manufacturer index for each window, optional |
| `openings` | Opening time of each window, optional |
| `witness` | Optional initial allocation, one window index per order |

Each window defines `length`, `p_fast`, `p_slow`, `e_fast`, `e_slow`, `fixed`,
`rate`, `alpha_num`, and `alpha_den`. The deterioration coefficient is
`alpha_num / alpha_den`. Input times, costs, quantities, and window parameters
use integer units. Rational inputs can be expressed in appropriately scaled
integer units. Fast mode requires less time and more energy per job than slow
mode. Windows belonging to the same manufacturer must be nonoverlapping.

For an order of quantity $q$ in position $r=1,2,\ldots$, energy is
$q e_m[1+\alpha(r-1)]$. An active window costs its fixed fee plus its time
rate multiplied by the response's processing duration. Energy is internally
scaled by `alpha_den`. Exported schedule energy is converted back to the input
energy units.

The bundled `witness` is an initial fast-capacity-feasible allocation. Both
solvers evaluate its manufacturers' optimal responses before using its cost.

## Output

The terminal reports status, global certification, best feasible cost,
lower bound, relative gap, and elapsed seconds. `--output` writes these values,
the order allocation, the detailed schedule, and solver statistics to JSON.

`global_certified` indicates a global optimality or infeasibility certificate.
`followers_certified` indicates that the returned allocation has certified
energy-optimal follower responses with the prescribed time tie-break.
A time-limited run may return a certified feasible allocation while global
optimality remains unresolved. A missing feasible allocation is reported as
`null`. For a positive incumbent cost, the reported percentage gap is
$100(\mathrm{UB}-\mathrm{LB})/\mathrm{UB}$.

Order and window indices in the output are zero-based. Sequence positions are
one-based. Time-limited runs can have slightly different incumbents and times
across machines.

## Python API

For use from another project, install the package with `python -m pip install -e .`.

```python
import json
from pathlib import Path

from qg_dpbb import Instance, SolverConfig, solve

data = json.loads(Path("examples/instance_100.json").read_text())
instance = Instance.from_dict(data)
result = solve(instance, SolverConfig(time_limit=60))
print(result.status, result.cost, result.lower_bound)
```

The Gurobi interface is `gurobi.solve_gurobi(instance, time_limit=60)` and
returns a JSON-compatible result dictionary.

## License

The source code and example are distributed under the MIT License. Gurobi is
distributed separately under its own license terms.
