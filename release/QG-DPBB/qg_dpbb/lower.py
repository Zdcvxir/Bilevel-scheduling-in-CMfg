"""Certified grouped branch and bound for the energy-minimizing follower."""

from fractions import Fraction
from math import isnan
from time import perf_counter

from .lower_bounds import GroupedProblem, capacity, cheap_upper, energy, response
from .model import Window, validate_quantities


def solve_grouped(
    q, w, time_limit=30, *, memo=True, max_cache=200000, tail=True, check_time=None,
):
    """Minimize scaled energy, then processing time, for one production window.

    Equal quantities are grouped. U1 bounds the remaining integer gain using
    fractional knapsack. ``memo`` caches finite interaction histories, and
    ``tail`` solves the final one or two groups directly. The returned
    ``(Response | None, info)`` reports
    certification separately from a feasible incumbent. A local or shared
    deadline, including preprocessing, returns ``status='time_limit'`` with an
    uncertified feasible response. The shared ``check_time`` callback should
    raise ``TimeoutError`` when its deadline has expired.
    """
    started = perf_counter()
    if not isinstance(w, Window):
        raise TypeError("window must be a qg_dpbb.model.Window")
    q = validate_quantities(q)
    if type(time_limit) not in (int, float) or isnan(time_limit) or time_limit < 0:
        raise ValueError("time_limit must be a nonnegative number")
    if type(max_cache) is not int or max_cache < 0:
        raise ValueError("max_cache must be a nonnegative integer")
    if check_time is not None and not callable(check_time):
        raise TypeError("check_time must be callable")
    budget = capacity(q, w)
    total = sum(q)
    scale = total + 1
    info = dict(
        status="optimal",
        certified=True,
        nodes=0,
        cache_hits=0,
        cache_resets=0,
        cache_peak=0,
        tail_calls=0,
        tail_combinations=0,
        memo=memo,
    )
    problem = None
    best_counts = []
    best_gain = 0
    # Before preprocessing completes, nonnegative deterioration and minimum
    # per-unit energy already give a valid (possibly weak) objective bound.
    lower_bound_score = w.alpha_den * w.e_slow * total * scale

    def deadline():
        if perf_counter() - started >= time_limit:
            raise TimeoutError("Follower deadline expired")
        if check_time is not None:
            check_time()
        if perf_counter() - started >= time_limit:
            raise TimeoutError("Follower deadline expired")

    def finish(status="optimal", mask=None):
        certified = status in ("optimal", "infeasible")
        info.update(status=status, certified=certified)
        if status == "infeasible":
            info["seconds"] = perf_counter() - started
            return None, info
        if mask is None:
            mask = problem.mask(best_counts) if problem is not None else 0
        answer = response(q, w, mask, info["nodes"], started)
        slow_quantity = (answer.time - w.p_fast * total) // (w.p_slow - w.p_fast)
        objective = answer.energy * scale + slow_quantity
        info.update(
            seconds=perf_counter() - started,
            energy=answer.energy,
            time=answer.time,
            objective=objective,
            lower_bound_score=objective if certified else lower_bound_score,
        )
        return answer, info

    if budget < 0:
        return finish("infeasible")

    try:
        deadline()
        if not q:
            return finish(mask=0)
        minimum = min(q)
        if budget < minimum:
            return finish(mask=0)
        if budget >= total:
            return finish(mask=(1 << len(q)) - 1)
        # Less than two minimum-sized orders fit in the slow-mode budget.
        # Identical quantities have identical energy and duration contributions.
        if budget < 2 * minimum:
            seen = set()
            best_score, best_mask = None, 0
            for index, quantity in enumerate(q):
                deadline()
                if quantity > budget or quantity in seen:
                    continue
                seen.add(quantity)
                mask = 1 << index
                value, _ = energy(q, w, mask, check_time=deadline)
                score = (value, quantity)
                if best_score is None or score < best_score:
                    best_score, best_mask = score, mask
            return finish(mask=best_mask)
        # If removing any order from the slow set closes its budget deficit,
        # an optimum has exactly one fast order; compare one per quantity group.
        if total - budget <= minimum:
            seen = set()
            best_score, best_mask = None, 0
            all_slow = (1 << len(q)) - 1
            for index, quantity in enumerate(q):
                deadline()
                if quantity in seen:
                    continue
                seen.add(quantity)
                mask = all_slow ^ (1 << index)
                value, _ = energy(q, w, mask, check_time=deadline)
                score = (value, total - quantity)
                if best_score is None or score < best_score:
                    best_score, best_mask = score, mask
            return finish(mask=best_mask)
        problem = GroupedProblem(q, w, check_time=deadline)
        counts = [0] * problem.g
        best_counts = counts[:]
        info.update(groups=problem.g, segments=len(problem.segments))
        live = []
        for depth in range(problem.g):
            deadline()
            live.append([index for index in range(depth) if problem.h[index][depth] > 0])
        cache = {}

        def improve(candidate):
            nonlocal best_gain, best_counts
            value = problem.gain(candidate)
            if value > best_gain:
                best_gain, best_counts = value, candidate[:]

        def fill(candidate, first=0):
            remaining = budget - sum(
                quantity * count for quantity, count in zip(problem.quantities, candidate)
            )
            marginal = problem.marginals(candidate)
            while True:
                deadline()
                feasible = [
                    index
                    for index in range(first, problem.g)
                    if candidate[index] < problem.sizes[index]
                    and problem.quantities[index] <= remaining
                ]
                if not feasible:
                    break
                index = max(
                    feasible,
                    key=lambda index: Fraction(
                        marginal[index],
                        problem.quantities[index],
                    ),
                )
                if marginal[index] <= 0:
                    break
                candidate[index] += 1
                remaining -= problem.quantities[index]
                for other in range(first, problem.g):
                    marginal[other] -= problem.h[other][index]
            improve(candidate)
            return candidate

        root_upper = cheap_upper(problem, list(range(problem.g)), problem.values, budget)
        lower_bound_score = problem.base - root_upper
        info["root_cheap_lower_bound"] = lower_bound_score
        greedy = fill(counts[:])
        # Improve the incumbent by feasible one-for-one mode exchanges, then
        # fill any capacity released by the exchange.
        for _ in range(2 * problem.g):
            deadline()
            marginal = problem.marginals(greedy)
            remaining = budget - sum(
                quantity * count for quantity, count in zip(problem.quantities, greedy)
            )
            move = None
            change = 0
            for first in range(problem.g):
                deadline()
                if not greedy[first]:
                    continue
                for second in range(problem.g):
                    if (
                        first == second
                        or greedy[second] == problem.sizes[second]
                        or problem.quantities[second] > remaining + problem.quantities[first]
                    ):
                        continue
                    gain = (
                        marginal[second]
                        + problem.h[first][second]
                        - marginal[first]
                        - problem.h[first][first]
                    )
                    if gain > change:
                        change, move = gain, (first, second)
            if move is None:
                break
            first, second = move
            greedy[first] -= 1
            greedy[second] += 1
            fill(greedy)
        info["initial_objective"] = problem.base - best_gain

        def visit(depth, remaining, value, marginal):
            nonlocal best_gain, best_counts, lower_bound_score
            deadline()
            info["nodes"] += 1
            if value > best_gain:
                best_gain, best_counts = value, counts[:]
            if depth == problem.g:
                return
            if memo and max_cache > 0:
                key = (depth, remaining, tuple(counts[index] for index in live[depth]))
                if cache.get(key, -1) >= value:
                    info["cache_hits"] += 1
                    return
                if len(cache) >= max_cache:
                    cache.clear()
                    info["cache_resets"] += 1
                cache[key] = value
                info["cache_peak"] = max(info["cache_peak"], len(cache))
            ids = [
                index for index in range(depth, problem.g) if problem.quantities[index] <= remaining
            ]
            all_slow_quantity = sum(
                problem.quantities[index] * problem.sizes[index] for index in ids
            )
            if all_slow_quantity <= remaining:
                candidate = counts[:]
                for index in ids:
                    candidate[index] = problem.sizes[index]
                improve(candidate)
                return
            if tail and len(ids) <= 2:
                # Every additional feasible slow order strictly improves energy.
                # Enumerate one count and fill the other, retaining time tie-breaks.
                info["tail_calls"] += 1
                first = min(
                    ids,
                    key=lambda index: min(
                        problem.sizes[index],
                        remaining // problem.quantities[index],
                    ),
                )
                second = next((index for index in ids if index != first), None)
                maximum = min(
                    problem.sizes[first],
                    remaining // problem.quantities[first],
                )
                for first_count in range(maximum + 1):
                    deadline()
                    info["tail_combinations"] += 1
                    second_count = (
                        min(
                            problem.sizes[second],
                            (remaining - first_count * problem.quantities[first])
                            // problem.quantities[second],
                        )
                        if second is not None
                        else 0
                    )
                    extra = (
                        first_count * marginal[first]
                        - problem.h[first][first] * first_count * (first_count - 1) // 2
                    )
                    if second is not None:
                        extra += (
                            second_count * marginal[second]
                            - problem.h[second][second] * second_count * (second_count - 1) // 2
                            - problem.h[first][second] * first_count * second_count
                        )
                    if value + extra > best_gain:
                        best_gain, best_counts = value + extra, counts[:]
                        best_counts[first] = first_count
                        if second is not None:
                            best_counts[second] = second_count
                return
            cheap = root_upper if depth == 0 else cheap_upper(problem, ids, marginal, remaining)
            upper = value + cheap
            if depth == 0:
                lower_bound_score = problem.base - upper
            if upper <= best_gain:
                return
            target = best_counts[depth]
            if info["nodes"] % 64 == 1:
                fill(counts[:], depth)
                if upper <= best_gain:
                    return
            maximum = min(
                problem.sizes[depth],
                remaining // problem.quantities[depth],
            )
            options = sorted(
                range(maximum + 1),
                key=lambda count: (abs(count - target), -count),
            )
            for count in options:
                counts[depth] = count
                delta = count * marginal[depth] - problem.h[depth][depth] * count * (count - 1) // 2
                updated = marginal[:]
                for index in range(depth + 1, problem.g):
                    updated[index] -= problem.h[index][depth] * count
                visit(
                    depth + 1, remaining - count * problem.quantities[depth], value + delta, updated
                )
            counts[depth] = 0

        visit(0, budget, 0, problem.values[:])
    except TimeoutError:
        return finish("time_limit")
    return finish()
