# QG-DPBB

This repository contains a Python scheduling solver, an optional Gurobi solver,
and an example input file.

## Main programs

- `run_example.py` runs QG-DPBB on a single instance.
- `gurobi.py` runs the optional Gurobi solver on the same input format.
- `qg_dpbb/` contains the QG-DPBB package.

## Requirements

QG-DPBB uses the Python standard library and requires Python 3.11 or later.
The Gurobi solver also requires `gurobipy` and a valid Gurobi license.

## Quick start

Run the bundled example from the repository directory:

```bash
python run_example.py
```

To select an input file, set the time limit in seconds, and save the result:

```bash
python run_example.py --instance examples/instance_100.json --time-limit 60 --output outputs/result.json
```

To run the optional Gurobi solver:

```bash
python -m pip install -e ".[gurobi]"
python gurobi.py --time-limit 60 --output outputs/gurobi.json
```

## Inputs and outputs

Use `examples/instance_100.json` as a template for your own input. The terminal
reports the solve status, objective value, lower bound, gap, and elapsed time.
If `--output` is specified, the program saves the result and any available
allocation and schedule to a JSON file.

## License

See `LICENSE` for the MIT License terms. Gurobi is licensed separately.
