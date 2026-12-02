"""Integer allocation bounds and exact prefix transition generation."""

import math
from collections.abc import MutableMapping
from functools import lru_cache
from time import perf_counter

from .model import Window


def duration_floor(total, largest, window):
    """Bound the duration of an energy-optimal response by slow-set maximality.

    ``largest`` is an upper bound on the largest selected order. Every feasible
    extra slow order strictly decreases energy, so an optimal slow set leaves
    fewer than ``largest`` units of its integer slow-mode capacity unused.
    """
    if total == 0:
        return 0
    fast_time = window.p_fast * total
    if fast_time > window.length:
        return math.inf
    if window.p_slow * total <= window.length:
        return window.p_slow * total
    difference = window.p_slow - window.p_fast
    slow_floor = max(0, (window.length - fast_time) // difference - largest + 1)
    return fast_time + difference * slow_floor


class FastAllocationBound:
    """Minimize all-fast cost after relaxing order indivisibility and response.

    ``a`` units are forced to the current window and ``b`` to later windows.
    Other units are free. Enumerating active windows and filling by unit rate
    gives an integer bound, including fixed charges. Its cache is bounded and
    ``check_time`` covers construction, computation, and cached queries.
    """

    def __init__(self, windows, max_cache, check_time=None):
        if check_time is not None and not callable(check_time):
            raise TypeError("check_time must be callable")
        if type(max_cache) is not int or max_cache < 0:
            raise ValueError("max_cache must be a nonnegative integer")
        self.check_time = check_time
        collected = []
        for window in windows:
            self._check_time()
            if not isinstance(window, Window):
                raise TypeError("windows must contain qg_dpbb.model.Window values")
            collected.append(window)
        self.windows = tuple(collected)
        self.caps = tuple(window.length // window.p_fast for window in self.windows)
        self.units = tuple(window.rate * window.p_fast for window in self.windows)
        self.options = []
        window_count = len(self.windows)
        for current in range(window_count):
            self._check_time()
            options = []
            for bits in range(1, 1 << (window_count - current)):
                if bits % 256 == 1:
                    self._check_time()
                chosen = tuple(
                    index for index in range(current, window_count) if bits >> (index - current) & 1
                )
                options.append(
                    (
                        current in chosen,
                        sum(self.windows[index].fixed for index in chosen),
                        tuple(sorted(chosen, key=lambda index: self.units[index])),
                    )
                )
            self.options.append(options)
        self._check_time()
        self.cached = lru_cache(maxsize=max_cache)(self._compute) if max_cache else None

    def _check_time(self):
        if self.check_time is not None:
            self.check_time()

    def __call__(self, window_index, total, a=0, b=0):
        """Return the all-fast bound for a suffix and forced current/later loads."""
        self._check_time()
        if (
            any(type(value) is not int for value in (window_index, total, a, b))
            or not 0 <= window_index <= len(self.windows)
            or total < 0
            or a < 0
            or b < 0
            or a + b > total
        ):
            raise ValueError("Invalid window, quantity, or forced quantities")
        compute = self.cached or self._compute
        return compute(window_index, total, a, b)

    def _compute(self, current, total, forced_current, forced_later):
        if not total:
            return 0
        if current >= len(self.windows):
            return math.inf
        if forced_current > self.caps[current] or forced_later > sum(self.caps[current + 1 :]):
            return math.inf
        best = math.inf
        for option_index, option in enumerate(self.options[current]):
            current_active, fixed, order = option
            if option_index % 256 == 0:
                self._check_time()
            if forced_current and not current_active:
                continue
            cost = fixed + forced_current * self.units[current]
            remaining = total - forced_current
            for index in order:
                capacity = self.caps[index]
                if index == current:
                    # Preserve the required later load even when current is cheap.
                    capacity = min(capacity, total - forced_later) - forced_current
                take = min(remaining, capacity)
                cost += take * self.units[index]
                remaining -= take
                if not remaining:
                    break
            if not remaining:
                best = min(best, cost)
        self._check_time()
        return best


class CombinedResponseBound:
    """Convolve response-duration floors for every remaining production window.

    ``largest`` bounds every order quantity and ``total`` bounds future query
    loads. Lazy range-minimum trees support forced current/later quantities.
    All pruning values use integer arithmetic. Cumulative counters include
    interrupted construction; ``max_cache`` bounds live range tables.

    This dominates FastAllocationBound for the same suffix and forced loads:
    both minimize over identical integer load allocations, and each window's
    duration_floor is at least its all-fast duration. Fixed costs are identical
    and rates are nonnegative, so taking minima preserves this inequality.
    """

    def __init__(self, windows, total, largest, check_time, stats, max_cache=32):
        if not callable(check_time):
            raise TypeError("check_time must be callable")
        if not isinstance(stats, MutableMapping):
            raise TypeError("stats must be a mutable mapping")
        for name in (
            "combined_build_seconds",
            "combined_table_entries",
            "combined_build_operations",
            "combined_queries",
            "combined_range_tables",
            "combined_range_entries",
            "combined_range_build_operations",
        ):
            stats.setdefault(name, 0)
        self.check_time, self.stats = check_time, stats
        self.total, self.largest = total, largest
        started = perf_counter()
        try:
            self.check_time()
            if (
                type(total) is not int
                or total < 0
                or type(largest) is not int
                or largest < (1 if total else 0)
            ):
                raise ValueError(
                    "total must be nonnegative; largest must be positive for nonempty demand"
                )
            if type(max_cache) is not int or max_cache <= 0:
                raise ValueError("max_cache must be a positive integer")
            collected = []
            for window in windows:
                self.check_time()
                if not isinstance(window, Window):
                    raise TypeError(
                        "windows must contain qg_dpbb.model.Window values",
                    )
                collected.append(window)
            self.windows = tuple(collected)
            self.caps = tuple(min(total, window.length // window.p_fast) for window in self.windows)
            self.suffix_caps = [0] * (len(self.windows) + 1)
            for index in range(len(self.windows) - 1, -1, -1):
                self.check_time()
                self.suffix_caps[index] = min(
                    total,
                    self.caps[index] + self.suffix_caps[index + 1],
                )
            self._build_suffix()
        finally:
            stats["combined_build_seconds"] += perf_counter() - started
        self.table = lru_cache(maxsize=max_cache)(self._build_range)

    def _blank(self, length, counter):
        """Allocate tables in chunks so large allocations respect the deadline."""
        row = []
        while len(row) < length:
            self.check_time()
            count = min(1024, length - len(row))
            row.extend([math.inf] * count)
            self.stats[counter] += count
        return row

    def _build_suffix(self):
        window_count = len(self.windows)
        # g holds each window's load costs; D holds suffix convolution minima.
        self.g = []
        self.D = [None] * (window_count + 1)
        operations = 0
        try:
            for index, window in enumerate(self.windows):
                costs = []
                self.g.append(costs)
                for load in range(self.caps[index] + 1):
                    if operations % 256 == 0:
                        self.check_time()
                    costs.append(
                        window.fixed
                        + window.rate
                        * duration_floor(
                            load,
                            min(load, self.largest),
                            window,
                        )
                        if load
                        else 0
                    )
                    self.stats["combined_table_entries"] += 1
                    operations += 1
            self.D[window_count] = self._blank(
                self.total + 1,
                "combined_table_entries",
            )
            self.D[window_count][0] = 0
            for index in range(window_count - 1, -1, -1):
                row = self._blank(self.total + 1, "combined_table_entries")
                self.D[index] = row
                own, later = self.g[index], self.D[index + 1]
                for quantity in range(self.suffix_caps[index] + 1):
                    best = math.inf
                    low = max(0, quantity - self.suffix_caps[index + 1])
                    high = min(self.caps[index], quantity)
                    for load in range(low, high + 1):
                        if operations % 256 == 0:
                            self.check_time()
                        best = min(best, own[load] + later[quantity - load])
                        operations += 1
                    row[quantity] = best
            self.check_time()
        finally:
            self.stats["combined_build_operations"] += operations

    def _build_range(self, current, total):
        started, operations = perf_counter(), 0
        try:
            self.check_time()
            low = max(0, total - self.suffix_caps[current + 1])
            high = min(total, self.caps[current])
            size = 1 << (high - low).bit_length()
            tree = self._blank(2 * size, "combined_range_entries")
            for load in range(low, high + 1):
                if operations % 256 == 0:
                    self.check_time()
                tree[size + load - low] = self.g[current][load] + self.D[current + 1][total - load]
                operations += 1
            for index in range(size - 1, 0, -1):
                if operations % 256 == 0:
                    self.check_time()
                tree[index] = min(tree[2 * index], tree[2 * index + 1])
                operations += 1
            self.check_time()
            self.stats["combined_range_tables"] += 1
            return size, low, high, tree
        finally:
            self.stats["combined_build_seconds"] += perf_counter() - started
            self.stats["combined_range_build_operations"] += operations
            self.stats["combined_build_operations"] += operations

    def __call__(self, window_index, total, a=0, b=0):
        """Bound a suffix with at least ``a`` current and ``b`` later units."""
        self.check_time()
        self.stats["combined_queries"] += 1
        if (
            any(type(value) is not int for value in (window_index, total, a, b))
            or not 0 <= window_index <= len(self.windows)
            or not 0 <= total <= self.total
            or a < 0
            or b < 0
            or a + b > total
        ):
            raise ValueError("Invalid window, quantity, or forced quantities")
        if not total:
            return 0
        if window_index == len(self.windows) or total > self.suffix_caps[window_index]:
            return math.inf
        if a > self.caps[window_index] or b > self.suffix_caps[window_index + 1]:
            return math.inf
        if not a and not b:
            return self.D[window_index][total]
        if a + b == total:
            return self.g[window_index][a] + self.D[window_index + 1][b]
        size, low, high, tree = self.table(window_index, total)
        left, right = max(a, low), min(total - b, high)
        left, right = size + left - low, size + right - low + 1
        best = math.inf
        while left < right:
            if left & 1:
                best = min(best, tree[left])
                left += 1
            if right & 1:
                right -= 1
                best = min(best, tree[right])
            left //= 2
            right //= 2
        return best


def prefix_allocations(
    counts, quantities, windows, window_index, best_value, stats, check_time, bound=None,
    *, use_prefix_bound=True, use_leaf_bound=True,
):
    """Yield surviving complete vectors in the original Cartesian order.

    ``best_value()`` is a feasible incumbent for this exact DP state. No
    ancestor cutoff is used to create an incorrectly memoized exact state.
    Disabling prefix bound queries retains capacity and cheap cost screening.
    Candidate-specific response bounds remain in the caller after a complete
    count vector has been formed.
    """
    for name in (
        "prefix_nodes",
        "prefix_capacity_prunes",
        "prefix_cost_prunes",
        "prefix_relax_calls",
        "prefix_relax_prunes",
        "prefix_skipped_candidates",
        "candidate_leaves",
        "prefix_leaf_relax_calls",
        "prefix_leaf_relax_prunes",
        "prefix_leaf_relax_skips",
    ):
        stats.setdefault(name, 0)
    group_count = len(counts)
    volume = [0] * (group_count + 1)
    combinations = [1] * (group_count + 1)
    for index in range(group_count - 1, -1, -1):
        volume[index] = volume[index + 1] + quantities[index] * counts[index]
        combinations[index] = combinations[index + 1] * (counts[index] + 1)
    total = volume[0]
    capacity = windows[window_index].length // windows[window_index].p_fast
    tail_capacity = sum(window.length // window.p_fast for window in windows[window_index + 1 :])
    unit = windows[window_index].p_fast * windows[window_index].rate
    tail_unit = min(
        (window.p_fast * window.rate for window in windows[window_index + 1 :]),
        default=unit,
    )
    tail_fixed = min((window.fixed for window in windows[window_index + 1 :]), default=0)
    selected = [0] * group_count

    def visit(index, forced_current, forced_later):
        stats["prefix_nodes"] += 1
        if stats["prefix_nodes"] % 256 == 1:
            check_time()
        free = volume[index]
        low = max(forced_current, total - tail_capacity)
        high = min(forced_current + free, capacity)
        if low > high:
            stats["prefix_capacity_prunes"] += 1
            stats["prefix_skipped_candidates"] += combinations[index]
            return
        upper = best_value()
        if bound is not None and math.isfinite(upper):
            fixed = (windows[window_index].fixed if low > 0 else 0) + (
                tail_fixed if total - high > 0 else 0
            )
            if total and low <= 0 and total - high <= 0:
                fixed = min(window.fixed for window in windows[window_index:])
            cheap = (
                fixed
                + forced_current * unit
                + forced_later * tail_unit
                + free * min(unit, tail_unit)
            )
            if cheap >= upper:
                stats["prefix_cost_prunes"] += 1
                stats["prefix_skipped_candidates"] += combinations[index]
                return
            if use_prefix_bound:
                leaf = index == group_count
                if use_leaf_bound or not leaf:
                    stats["prefix_relax_calls"] += 1
                    if leaf:
                        stats["prefix_leaf_relax_calls"] += 1
                    if bound(window_index, total, forced_current, forced_later) >= upper:
                        stats["prefix_relax_prunes"] += 1
                        if leaf:
                            stats["prefix_leaf_relax_prunes"] += 1
                        stats["prefix_skipped_candidates"] += combinations[index]
                        return
                else:
                    stats["prefix_leaf_relax_skips"] += 1
        if index == group_count:
            stats["candidate_leaves"] += 1
            yield tuple(selected)
            return
        quantity, count = quantities[index], counts[index]
        for number in range(count, -1, -1):
            selected[index] = number
            yield from visit(
                index + 1,
                forced_current + quantity * number,
                forced_later + quantity * (count - number),
            )

    check_time()
    try:
        yield from visit(0, 0, 0)
    finally:
        stats["prefix_internal_relax_calls"] = (
            stats["prefix_relax_calls"] - stats["prefix_leaf_relax_calls"]
        )
        stats["prefix_internal_relax_prunes"] = (
            stats["prefix_relax_prunes"] - stats["prefix_leaf_relax_prunes"]
        )
