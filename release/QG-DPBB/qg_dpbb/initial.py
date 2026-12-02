"""Budgeted multistart construction and certified local initial improvement."""

import math
from itertools import combinations
from time import perf_counter

from .bounds import duration_floor


def plan_bound(q, windows, assignment):
    """Return a valid response-cost lower bound for a complete assignment."""
    if len(assignment) != len(q) or any(
        type(index) is not int or not 0 <= index < len(windows) for index in assignment
    ):
        raise ValueError("A complete assignment must select a window for each order")
    value = 0
    for index, window in enumerate(windows):
        selected = [quantity for quantity, chosen in zip(q, assignment) if chosen == index]
        if not selected:
            continue
        total = sum(selected)
        if total * window.p_fast > window.length:
            return math.inf
        value += window.fixed + window.rate * duration_floor(
            total,
            max(selected),
            window,
        )
    return value


def priority_orders(windows):
    """Yield each resource's cyclic start without storing all rotations at once."""
    base = tuple(sorted(range(len(windows)), key=lambda index: (
        windows[index].rate * windows[index].p_fast, windows[index].fixed, index,
    )))
    for start in range(len(base)):
        yield base[start:] + base[:start]


def descending_greedy(q, windows, check_time, *, priority=None, order=None):
    """Place each descending order in the first resource with enough fast capacity."""
    priority = next(priority_orders(windows)) if priority is None else priority
    order = sorted(range(len(q)), key=lambda index: (-q[index], index)) if order is None else order
    loads, assignment = [0] * len(windows), [-1] * len(q)
    for job in order:
        check_time()
        chosen = next((index for index in priority
                       if (loads[index] + q[job]) * windows[index].p_fast <= windows[index].length),
                      None)
        if chosen is None:
            return None
        assignment[job] = chosen
        loads[chosen] += q[job]
    return tuple(assignment)


def warm_start(ev, budget, *, max_evaluations=32, max_rounds=2):
    """Only certified complete plans improve the incumbent; preserve the deadline."""
    started, original_deadline = perf_counter(), ev.deadline
    before, calls_before = ev.best_cost, ev.calls
    ev.deadline = min(original_deadline, started + budget)
    ev.stats.update(
        heuristic_policy="multistart_descending_first_fit_move_swap", heuristic_budget=budget,
        heuristic_evaluations=0, heuristic_bound_skips=0, heuristic_budget_stop=False,
        heuristic_rounds=0, heuristic_moves=0, heuristic_swaps=0,
        heuristic_greedy_feasible=False,
        heuristic_starts=0, heuristic_feasible_starts=0, heuristic_greedy_evaluations=0,
    )
    seen = set()

    def evaluate(plan, operator):
        ev.check_time()
        if plan in seen:
            return False
        seen.add(plan)
        if plan_bound(ev.q, ev.windows, plan) >= ev.best_cost:
            ev.stats["heuristic_bound_skips"] += 1
            return False
        ev.stats["heuristic_evaluations"] += 1
        if operator == "greedy":
            ev.stats["heuristic_greedy_evaluations"] += 1
        else:
            ev.stats[f"heuristic_{operator}"] += 1
        previous = ev.best_cost
        ev.evaluate(plan)
        return ev.best_cost < previous

    def neighbors(current):
        representatives = {}
        for job, chosen in enumerate(current):
            representatives.setdefault((ev.q[job], chosen), job)
        for (_, old), job in representatives.items():
            for chosen in range(len(ev.windows)):
                if chosen != old:
                    plan = list(current)
                    plan[job] = chosen
                    yield tuple(plan), "moves"
        for ((q1, w1), first), ((q2, w2), second) in combinations(representatives.items(), 2):
            if w1 != w2 and q1 != q2:
                plan = list(current)
                plan[first], plan[second] = plan[second], plan[first]
                yield tuple(plan), "swaps"

    try:
        ev.check_time()
        order = tuple(sorted(range(len(ev.q)), key=lambda index: (-ev.q[index], index)))
        for priority in priority_orders(ev.windows):
            ev.check_time()
            if ev.stats["heuristic_evaluations"] >= max_evaluations:
                break
            ev.stats["heuristic_starts"] += 1
            greedy = descending_greedy(ev.q, ev.windows, ev.check_time,
                                       priority=priority, order=order)
            if greedy is not None:
                ev.stats["heuristic_greedy_feasible"] = True
                ev.stats["heuristic_feasible_starts"] += 1
                evaluate(greedy, "greedy")
        for _ in range(max_rounds):
            ev.check_time()
            if ev.best_assignment is None or ev.stats["heuristic_evaluations"] >= max_evaluations:
                break
            ev.stats["heuristic_rounds"] += 1
            for plan, operator in neighbors(ev.best_assignment):
                ev.check_time()
                if ev.stats["heuristic_evaluations"] >= max_evaluations:
                    return
                if evaluate(plan, operator):
                    break
            else:
                break
    except TimeoutError:
        ev.stats["heuristic_budget_stop"] = True
    finally:
        ev.deadline = original_deadline
        ev.stats.update(
            heuristic_seconds=perf_counter() - started,
            heuristic_initial_cost=before, heuristic_final_cost=ev.best_cost,
            heuristic_follower_calls=ev.calls - calls_before,
        )
