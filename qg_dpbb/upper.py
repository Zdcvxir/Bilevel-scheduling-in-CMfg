"""Exact count-state dynamic programming with prefix branch-and-bound pruning."""

import math
from functools import lru_cache

from .bounds import FastAllocationBound, duration_floor, prefix_allocations


def solve_count_dp(oracle, combined_bound, *, use_prefix_bound=True, use_leaf_bound=True):
    """Memoize exact state optima, pruning against each state's own feasible UB.

    A state is (next window, remaining multiplicities by quantity). An ancestor
    cutoff is never stored as an exact state value. Orders of equal quantity are
    interchangeable because this model has no order-specific route or due date.
    A supplied combined bound dominates the all-fast bound on every forced-load
    domain; None selects the all-fast bound for the without-combined ablation.
    """
    config, stats = oracle.config, oracle.stats
    fast_bound = (
        FastAllocationBound(
            oracle.windows, config.allocation_cache_entries, check_time=oracle.check_time
        )
        if combined_bound is None
        else None
    )
    allocation_bound = combined_bound if combined_bound is not None else fast_bound
    stats["allocation_bound_source"] = (
        "combined_response" if combined_bound is not None else "all_fast"
    )

    quantities, ids, full = oracle.group_quantities, oracle.group_ids, oracle.full_counts
    window_count = len(oracle.windows)
    suffix_capacity = [0] * (window_count + 1)
    suffix_max_capacity = [0] * (window_count + 1)
    for index in reversed(range(window_count)):
        window = oracle.windows[index]
        capacity = window.length // window.p_fast
        suffix_capacity[index] = capacity + suffix_capacity[index + 1]
        suffix_max_capacity[index] = max(capacity, suffix_max_capacity[index + 1])

    def quantity(counts):
        return sum(q * number for q, number in zip(quantities, counts))

    def assignment(path):
        answer, used = [-1] * len(oracle.q), [0] * len(ids)
        for index, counts in enumerate(path):
            for k, number in enumerate(counts):
                for job in ids[k][used[k] : used[k] + number]:
                    answer[job] = index
                used[k] += number
        if any(index < 0 for index in answer):
            raise AssertionError("An exact path must assign every order")
        return tuple(answer)

    @lru_cache(maxsize=config.upper_cache_entries)
    def dp(window_index, counts):
        oracle.check_time()
        stats["states"] += 1
        state_total = quantity(counts)
        if not state_total:
            return 0, ((0,) * len(counts),) * (window_count - window_index)
        if (
            state_total > suffix_capacity[window_index]
            or max(q for q, number in zip(quantities, counts) if number)
            > suffix_max_capacity[window_index]
        ):
            stats["capacity_prunes"] += 1
            return math.inf, ()
        if window_index == window_count - 1:
            return oracle.cost_counts(window_index, counts), (counts,)
        best, path = math.inf, ()
        if window_index == 0 and counts == full and oracle.best_assignment is not None:
            path = tuple(
                tuple(sum(oracle.best_assignment[job] == index for job in group) for group in ids)
                for index in range(window_count)
            )
            best = oracle.best_cost
        window = oracle.windows[window_index]
        candidates = prefix_allocations(
            counts,
            quantities,
            oracle.windows,
            window_index,
            lambda: best,
            stats,
            oracle.check_time,
            allocation_bound,
            use_prefix_bound=use_prefix_bound,
            use_leaf_bound=use_leaf_bound,
        )
        for selected in candidates:
            oracle.check_time()
            stats["transitions"] += 1
            remaining = tuple(number - own for number, own in zip(counts, selected))
            total = quantity(selected)
            tail_lower = allocation_bound(window_index + 1, state_total - total)
            if math.isinf(tail_lower):
                stats["capacity_prunes"] += 1
                continue
            if total:
                stats["response_bound_calls"] += 1
                largest = next(
                    q for q, number in zip(reversed(quantities), reversed(selected)) if number
                )
                own_lower = window.fixed + window.rate * duration_floor(total, largest, window)
                if own_lower + tail_lower >= best:
                    stats["cost_prunes"] += 1
                    stats["response_bound_prunes"] += 1
                    continue
            own_cost = oracle.cost_counts(window_index, selected)
            if not math.isfinite(own_cost):
                continue
            if own_cost + tail_lower >= best:
                stats["cost_prunes"] += 1
                continue
            tail, tail_path = dp(window_index + 1, remaining)
            if own_cost + tail < best:
                best, path = own_cost + tail, (selected,) + tail_path
                if window_index == 0:
                    oracle.evaluate(assignment(path))
        return best, path

    try:
        value, path = dp(0, full)
        return value, assignment(path) if math.isfinite(value) else None
    finally:
        bound_info = fast_bound.cached.cache_info() if fast_bound is not None else None
        dp_info = dp.cache_info()
        stats.update(
            allocation_bound_cache_hits=bound_info.hits if bound_info is not None else 0,
            allocation_bound_cache_entries=bound_info.currsize if bound_info is not None else 0,
            dp_cache_hits=dp_info.hits,
            dp_cache_entries=dp_info.currsize,
            quantity_groups=len(full),
            possible_count_states=math.prod(number + 1 for number in full),
        )
        if fast_bound is not None:
            fast_bound.cached.cache_clear()
        dp.cache_clear()
