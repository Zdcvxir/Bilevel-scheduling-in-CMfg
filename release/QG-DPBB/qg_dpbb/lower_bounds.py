"""Grouped interval representation and certified integer follower bounds."""

from collections import defaultdict
from fractions import Fraction
from time import perf_counter

from .model import Response


def energy(quantities, window, mask, check_time=None):
    """Return scaled energy and the optimal descending-weight order."""
    weights = []
    for index, quantity in enumerate(quantities):
        if check_time is not None and index % 256 == 0:
            check_time()
        coefficient = window.e_slow if mask >> index & 1 else window.e_fast
        weights.append(quantity * coefficient)
    order = tuple(
        sorted(
            range(len(quantities)),
            key=lambda index: (-weights[index], index),
        )
    )
    if check_time is not None:
        check_time()
    value = sum(
        weights[index] * (window.alpha_den + window.alpha_num * position)
        for position, index in enumerate(order)
    )
    return value, order


def capacity(quantities, window):
    """Return slow-mode capacity for inputs already validated by the solver."""
    fast_time = window.p_fast * sum(quantities)
    return (window.length - fast_time) // (window.p_slow - window.p_fast)


def response(quantities, window, mask, nodes, started):
    """Build a response from a slow-mode mask and the solver start time."""
    value, order = energy(quantities, window, mask)
    slow_quantity = sum(quantity for index, quantity in enumerate(quantities) if mask >> index & 1)
    duration = window.p_fast * sum(quantities) + (window.p_slow - window.p_fast) * slow_quantity
    return Response(value, duration, mask, order, nodes, perf_counter() - started)


def pair_data(quantities, window, check_time=None):
    """Return all-fast energy, individual gains, and nonzero pair penalties.

    ``check_time`` is called throughout preprocessing, including energy sorting,
    so a shared upper-level deadline also covers follower initialization.
    """
    base, _ = energy(quantities, window, 0, check_time)
    gains = []
    for index in range(len(quantities)):
        if check_time is not None:
            check_time()
        gains.append(base - energy(quantities, window, 1 << index, check_time)[0])
    penalties = {}
    for first in range(len(quantities)):
        if check_time is not None:
            check_time()
        for second in range(first + 1, len(quantities)):
            if check_time is not None and second % 256 == 0:
                check_time()
            penalty = window.alpha_num * max(
                0,
                window.e_fast * min(quantities[first], quantities[second])
                - window.e_slow * max(quantities[first], quantities[second]),
            )
            if penalty:
                penalties[first, second] = penalty
    return base, tuple(gains), penalties


class GroupedProblem:
    """Group validated solver inputs and express pair penalties as interval loads."""

    def __init__(self, quantities, window, check_time=None):
        self.q = tuple(quantities)
        self.w = window
        self.check_time = check_time
        if check_time is not None:
            check_time()
        self.budget = capacity(self.q, window)
        self.scale = sum(self.q) + 1
        # A grouped solve needs individual gains but never consumes pair_data's
        # order-pair dictionary; interactions are built by quantity group below.
        base, _ = energy(self.q, window, 0, check_time)
        self.base = base * self.scale
        grouped = defaultdict(list)
        ordered = sorted(range(len(self.q)), key=lambda index: (self.q[index], index))
        for index in ordered:
            if check_time is not None and index % 256 == 0:
                check_time()
            grouped[self.q[index]].append(index)
        self.groups = list(grouped.values())
        self.g = len(self.groups)
        self.quantities = [self.q[group[0]] for group in self.groups]
        self.sizes = [len(group) for group in self.groups]
        self.values = []
        for group in self.groups:
            if check_time is not None:
                check_time()
            representative = group[0]
            # Equal-quantity orders have the same per-mode weight, so a single
            # change to slow mode yields identical energy for every group member.
            gain = base - energy(self.q, window, 1 << representative, check_time)[0]
            self.values.append(gain * self.scale - self.q[representative])
        self.h = []
        for first in self.quantities:
            if check_time is not None:
                check_time()
            row = []
            for index, second in enumerate(self.quantities):
                if check_time is not None and index % 256 == 0:
                    check_time()
                row.append(
                    window.alpha_num
                    * self.scale
                    * max(
                        0,
                        window.e_fast * min(first, second) - window.e_slow * max(first, second),
                    )
                )
            self.h.append(row)
        endpoints = sorted(
            {
                coefficient * quantity
                for quantity in self.quantities
                for coefficient in (window.e_slow, window.e_fast)
            }
        )
        self.segments = []
        for left, right in zip(endpoints, endpoints[1:]):
            if check_time is not None:
                check_time()
            cover = tuple(
                index
                for index, quantity in enumerate(self.quantities)
                if window.e_slow * quantity <= left and right <= window.e_fast * quantity
            )
            if cover and window.alpha_num:
                coefficient = window.alpha_num * self.scale * (right - left)
                self.segments.append((coefficient, cover))
        self.prefix = []
        for group in self.groups:
            if check_time is not None:
                check_time()
            masks = [0]
            for position, index in enumerate(group):
                if check_time is not None and position % 256 == 0:
                    check_time()
                masks.append(masks[-1] | 1 << index)
            self.prefix.append(masks)

    def mask(self, counts):
        """Choose the first ``count`` original indices in each equal-quantity group."""
        return sum(self.prefix[index][count] for index, count in enumerate(counts))

    def gain(self, counts):
        """Return the lexicographic gain: energy saving times scale minus slow units."""
        value = sum(coefficient * count for coefficient, count in zip(self.values, counts))
        for coefficient, cover in self.segments:
            if self.check_time is not None:
                self.check_time()
            load = sum(counts[index] for index in cover)
            value -= coefficient * load * (load - 1) // 2
        return value

    def marginals(self, counts):
        """Return the gain of adding one slow order to each group."""
        marginal = []
        for index in range(self.g):
            if self.check_time is not None:
                self.check_time()
            marginal.append(
                self.values[index]
                - sum(self.h[index][other] * count for other, count in enumerate(counts))
            )
        return marginal


def cheap_upper(problem, ids, marginal, budget):
    """Preserve within-group diminishing returns, relaxing cross-group losses."""
    items = []
    for index in ids:
        if problem.check_time is not None:
            problem.check_time()
        maximum = min(problem.sizes[index], budget // problem.quantities[index])
        for count in range(maximum):
            if problem.check_time is not None and count % 256 == 0:
                problem.check_time()
            value = marginal[index] - problem.h[index][index] * count
            if value > 0:
                items.append(
                    (Fraction(value, problem.quantities[index]), value, problem.quantities[index])
                )
    upper = 0
    for _, value, quantity in sorted(items, reverse=True):
        if problem.check_time is not None:
            problem.check_time()
        if quantity <= budget:
            upper += value
            budget -= quantity
        else:
            upper += value * budget // quantity
            break
    return upper
