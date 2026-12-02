"""Shared single-instance command line for the two public solvers."""

import argparse
import json
import math
from pathlib import Path

from .config import SolverConfig
from .model import Instance
from .solver import solve


def run_cli(solver, *, method):
    """Read one instance, call the solver and optionally save its full result."""
    parser = argparse.ArgumentParser(description=f"Solve one instance using {method}.")
    parser.add_argument(
        "--instance", type=Path,
        default=Path(__file__).resolve().parents[1] / "examples" / "instance_100.json",
        help="input JSON file (default: the bundled 100-order example)",
    )
    parser.add_argument(
        "--time-limit", type=float, default=60.0,
        help="total solution budget in seconds (default: 60)",
    )
    parser.add_argument("--output", type=Path, help="write the complete result to this JSON file")
    args = parser.parse_args()
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be a finite positive number")
    if args.output is not None and args.output.resolve() == args.instance.resolve():
        parser.error("--output must differ from the input instance")
    try:
        instance = Instance.from_dict(json.loads(args.instance.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError) as error:
        parser.error(f"Cannot read instance: {error}")

    print(f"Method: {method}", flush=True)
    print(
        f"Instance: {instance.name} | {len(instance.quantities)} orders | "
        f"{len(instance.windows)} windows | {args.time_limit:g} s limit",
        flush=True,
    )
    result = solver(instance, args.time_limit)
    result["method"] = method
    result["instance"] = instance.name
    result["time_limit"] = args.time_limit
    print(f"Status: {result['status']}")
    print(f"Global certification: {result['global_certified']}")
    print(f"Best feasible cost: {result['cost']}")
    print(f"Lower bound: {result['lower_bound']}")
    gap = result["bound_gap_pct"]
    print("Gap: unavailable" if gap is None else f"Gap: {gap:.6f}%")
    print(f"Elapsed: {result['seconds']:.3f} s")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        print(f"Result saved to {args.output.resolve()}")


def solve_example(instance, time_limit):
    return solve(instance, SolverConfig(time_limit=time_limit)).to_dict()


def main():
    run_cli(solve_example, method="QG-DPBB")
