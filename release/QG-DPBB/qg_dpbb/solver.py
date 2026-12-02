"""Public exact solver: initial construction + combined response bound + DP/BB."""

import math
from dataclasses import dataclass
from time import perf_counter

from .bounds import CombinedResponseBound, FastAllocationBound
from .config import SolverConfig
from .initial import warm_start
from .model import Instance
from .responses import OptimalBoundReached, ResponseOracle, export_schedule, greedy_witness
from .upper import solve_count_dp


@dataclass(frozen=True)
class SolveResult:
    status: str
    cost: int | None
    lower_bound: int | None
    assignment: tuple[int, ...] | None
    schedule: tuple[dict, ...]
    seconds: float
    certificate: str | None
    stats: dict
    incumbent_history: tuple[dict, ...]
    lower_bound_history: tuple[dict, ...]

    @property
    def global_certified(self):
        return self.certificate is not None

    def to_dict(self):
        gap = (
            100 * (self.cost - self.lower_bound) / self.cost
            if self.cost and self.lower_bound is not None
            else 0
            if self.cost == 0
            else None
        )
        result = dict(
            status=self.status,
            cost=self.cost,
            lower_bound=self.lower_bound,
            assignment=self.assignment,
            schedule=self.schedule,
            seconds=self.seconds,
            certificate=self.certificate,
            global_certified=self.global_certified,
            followers_certified=self.assignment is not None,
            bound_gap_pct=gap,
            incumbent_history=self.incumbent_history,
            lower_bound_history=self.lower_bound_history,
            **self.stats,
        )
        return json_ready(result)


def json_ready(value):
    """Represent unavailable bounds/incumbents as null in exported diagnostics."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def solve(instance: Instance | dict, config: SolverConfig | None = None) -> SolveResult:
    """Solve the bilevel model with energy/time lexicographic follower responses.

    This function performs no file I/O and imports no commercial solver. The
    limit covers construction, bounds, follower certification and exact search;
    final validation/export is reported outside the algorithm clock.
    """
    return _solve(instance, config)


def _solve(
    instance, config, *, improve_initial=True, use_combined=True, use_prefix_bound=True,
    use_leaf_bound=True,
):
    """Shared orchestration; independent ablations disable one component.

    These internal switches preserve the same witness, exact search, response
    certification, deadline handling and result construction in every variant.
    """
    started = perf_counter()
    if isinstance(instance, dict):
        instance = Instance.from_dict(instance)
    if not isinstance(instance, Instance):
        raise TypeError("instance must be an Instance or its serialized dictionary")
    config = SolverConfig() if config is None else config
    if not isinstance(config, SolverConfig):
        raise TypeError("config must be a SolverConfig")
    oracle = ResponseOracle(instance, config, started)
    lower, status, certificate, initial = 0, "time_limit", None, None
    history = [dict(seconds=0.0, lower_bound=lower)]
    try:
        lower = FastAllocationBound(oracle.windows, max_cache=0, check_time=oracle.check_time)(
            0, sum(oracle.q)
        )
        oracle.global_lower_bound = lower
        history.append(dict(seconds=perf_counter() - started, lower_bound=lower))
        if math.isinf(lower):
            status, certificate = "infeasible", "capacity_bound"
        else:
            witness = (
                instance.witness
                if instance.witness is not None
                else greedy_witness(instance, check_time=oracle.check_time)
            )
            if witness is not None:
                initial = oracle.evaluate(witness)
            if improve_initial:
                warm_start(oracle, config.initialization_budget)
            combined = None
            if use_combined:
                combined = CombinedResponseBound(
                    oracle.windows,
                    sum(oracle.q),
                    max(oracle.q, default=0),
                    oracle.check_time,
                    oracle.stats,
                    max_cache=config.combined_range_tables,
                )
                lower = max(lower, combined(0, sum(oracle.q)))
            oracle.global_lower_bound = lower
            history.append(dict(seconds=perf_counter() - started, lower_bound=lower))
            if oracle.best_cost < lower:
                raise AssertionError("Lower bound exceeds a certified incumbent")
            if oracle.best_assignment is not None and oracle.best_cost == lower:
                raise OptimalBoundReached()
            value, assignment = solve_count_dp(
                oracle, combined, use_prefix_bound=use_prefix_bound, use_leaf_bound=use_leaf_bound,
            )
            if assignment is None:
                status, certificate = "infeasible", "exact_dp"
                lower = math.inf
            else:
                if oracle.evaluate(assignment) != value or oracle.best_cost != value:
                    raise AssertionError("Exact DP certificate disagrees with certified responses")
                lower, status, certificate = value, "optimal", "exact_dp"
    except OptimalBoundReached:
        status, certificate = "optimal", "bound_equality_early"
        if initial is None:
            initial = oracle.best_cost
    except TimeoutError:
        status = "time_limit"
    elapsed = perf_counter() - started
    cost = oracle.best_cost if oracle.best_assignment is not None else None
    if cost is not None and cost < lower:
        raise AssertionError("Invalid global lower bound")
    if cost is not None and cost == lower:
        status, certificate = "optimal", certificate or "bound_equality"
    public_lower = int(lower) if math.isfinite(lower) else None
    history.append(dict(seconds=elapsed, lower_bound=public_lower))
    for point in history:
        if point["lower_bound"] is not None and not math.isfinite(point["lower_bound"]):
            point["lower_bound"] = None
    stats = dict(
        oracle.stats,
        initial_cost=initial,
        follower_calls=oracle.calls,
        cache_hits=oracle.hits,
        cache_evictions=oracle.cache_evictions,
        follower_nodes=oracle.nodes,
        follower_seconds=oracle.follower_seconds,
        cache_entries=len(oracle.cache),
    )
    return SolveResult(
        status,
        cost,
        public_lower,
        oracle.best_assignment,
        export_schedule(oracle),
        elapsed,
        certificate,
        stats,
        tuple(oracle.incumbent_history),
        tuple(history),
    )
