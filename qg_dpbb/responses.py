"""Certified follower responses, bounded caches and complete leader incumbents."""

import math
from collections import OrderedDict
from time import perf_counter

from .config import SolverConfig
from .lower import solve_grouped
from .model import Instance, Response
from .schedule import export_plan


class OptimalBoundReached(Exception):
    """A certified complete plan equals a valid global lower bound."""


class FollowerUncertified(TimeoutError):
    """An interrupted follower response cannot define a bilevel feasible cost."""


class ResponseOracle:
    """Only certified responses enter caches and platform-cost calculations.

    Equal quantities are interchangeable under this model. Cache keys use counts
    in fixed quantity groups. Cost queries need no local-order reconstruction;
    complete-plan queries map canonical responses to the requested order IDs.
    The current incumbent's responses are pinned separately for export after a
    timeout, even when the ordinary LRU cache has evicted them.
    """

    def __init__(self, instance: Instance, config: SolverConfig, started: float):
        self.instance, self.config = instance, config
        self.q, self.windows = instance.quantities, instance.windows
        self.started, self.deadline = started, started + config.time_limit
        groups = {}
        for job, quantity in enumerate(self.q):
            groups.setdefault(quantity, []).append(job)
        self.group_quantities = tuple(sorted(groups))
        self.group_ids = tuple(tuple(groups[q]) for q in self.group_quantities)
        self.full_counts = tuple(map(len, self.group_ids))
        self.group_masks = tuple(sum(1 << job for job in ids) for ids in self.group_ids)
        self.cache = OrderedDict()
        self.best_responses = {}
        self.best_count_costs = {}
        self.best_cost, self.best_assignment = math.inf, None
        self.global_lower_bound = 0
        self.replay_only = False
        self.calls = self.hits = self.nodes = self.cache_evictions = 0
        self.follower_seconds = 0.0
        self.incumbent_history = []
        self.stats = dict(
            states=0,
            transitions=0,
            capacity_prunes=0,
            cost_prunes=0,
            response_bound_calls=0,
            response_bound_prunes=0,
            bound_checks=0,
        )

    def check_time(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError("Global solution budget exhausted")

    def _counts(self, mask):
        return tuple((mask & group).bit_count() for group in self.group_masks)

    def _response_counts(self, window_index, counts):
        """Fetch a canonical certified response; callers check their deadline."""
        key = window_index, counts
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            answer = self.cache[key]
        else:
            if self.replay_only:
                raise AssertionError("Export attempted an uncached follower solve")
            ordered = tuple(
                quantity
                for quantity, count in zip(self.group_quantities, counts)
                for _ in range(count)
            )
            started = perf_counter()
            self.calls += 1
            answer, info = solve_grouped(
                ordered,
                self.windows[window_index],
                time_limit=max(0.0, self.deadline - started),
                max_cache=self.config.lower_cache_entries,
                check_time=self.check_time,
            )
            self.follower_seconds += perf_counter() - started
            self.nodes += info.get("nodes", 0)
            if not info["certified"]:
                raise FollowerUncertified("Follower optimum was not certified")
            if len(self.cache) >= self.config.response_cache_entries:
                self.cache.popitem(last=False)
                self.cache_evictions += 1
            self.cache[key] = answer
        return answer

    def get(self, window_index, mask):
        if not self.replay_only:
            self.check_time()
        if (window_index, mask) in self.best_responses:
            self.hits += 1
            return self.best_responses[window_index, mask]
        answer = self._response_counts(window_index, self._counts(mask))
        if answer is None:
            return None
        quantities = tuple(q for j, q in enumerate(self.q) if mask >> j & 1)
        indices = tuple(sorted(range(len(quantities)), key=lambda j: (quantities[j], j)))
        return Response(
            answer.energy,
            answer.time,
            sum(1 << indices[j] for j in range(len(indices)) if answer.slow_mask >> j & 1),
            tuple(indices[j] for j in answer.order),
            answer.nodes,
            answer.seconds,
        )

    def cost(self, window_index, mask):
        if not mask:
            return 0
        return self.cost_counts(window_index, self._counts(mask))

    def cost_counts(self, window_index, counts):
        """Internal DP lookup: counts use this oracle's fixed quantity groups."""
        self.check_time()
        if not any(counts):
            return 0
        key = window_index, counts
        if key in self.best_count_costs:
            self.hits += 1
            return self.best_count_costs[key]
        answer = self._response_counts(window_index, counts)
        window = self.windows[window_index]
        return window.fixed + window.rate * answer.time if answer is not None else math.inf

    def evaluate(self, assignment):
        """Evaluate a complete allocation; partial costs never update the UB."""
        assignment = tuple(assignment)
        if len(assignment) != len(self.q) or any(
            type(window_index) is not int or not 0 <= window_index < len(self.windows)
            for window_index in assignment
        ):
            raise ValueError("A complete valid window assignment is required")
        self.check_time()
        value, saved, count_costs = 0, {}, {}
        for index, window in enumerate(self.windows):
            mask = sum(1 << j for j, target in enumerate(assignment) if target == index)
            if not mask:
                continue
            answer = self.get(index, mask)
            if answer is None:
                return math.inf
            saved[index, mask] = answer
            cost = window.fixed + window.rate * answer.time
            count_costs[index, self._counts(mask)] = cost
            value += cost
        if value < self.best_cost:
            self.best_cost, self.best_assignment = value, assignment
            self.best_responses = saved
            self.best_count_costs = count_costs
            self.incumbent_history.append(dict(seconds=perf_counter() - self.started, cost=value))
            self.stats["bound_checks"] += 1
            if value < self.global_lower_bound:
                raise AssertionError("A lower bound exceeds a certified complete plan")
            if value == self.global_lower_bound:
                raise OptimalBoundReached()
        return value


def greedy_witness(instance: Instance, check_time=lambda: None):
    """Return a fast-capacity packing, or None without claiming infeasibility."""
    remaining = [window.length // window.p_fast for window in instance.windows]
    assignment = [-1] * len(instance.quantities)
    for job in sorted(range(len(assignment)), key=lambda j: (-instance.quantities[j], j)):
        check_time()
        available = [
            window_index
            for window_index, capacity in enumerate(remaining)
            if capacity >= instance.quantities[job]
        ]
        if not available:
            return None
        chosen = max(available, key=lambda window_index: (remaining[window_index], -window_index))
        assignment[job] = chosen
        remaining[chosen] -= instance.quantities[job]
    return tuple(assignment)


def export_schedule(oracle: ResponseOracle):
    """Export pinned responses only, after stopping the algorithm clock."""
    if oracle.best_assignment is None:
        return ()
    oracle.replay_only = True
    plan = export_plan(oracle.instance, oracle.best_assignment, oracle.get)
    if sum(row["cost"] for row in plan) != oracle.best_cost:
        raise AssertionError("Exported platform cost differs from incumbent")
    return tuple(plan)
