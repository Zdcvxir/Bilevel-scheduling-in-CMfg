"""Gurobi comparison for the bilevel scheduling formulation in Section 3.2.

Comments (1)-(14) refer to the manuscript equations. Python indices start at
zero, modes 0/1 mean F/S, and ``u`` is the paper's window-use variable ``y``.
Energy is multiplied by each window's ``alpha_den`` for integer arithmetic.

The leader uses an order-position-mode MILP. Constraint (7), the follower
argmin condition, is enforced by exact Gurobi follower solves and conditional
energy cuts in the callback. Each follower minimizes energy first and duration
second, implementing the tie rule in Section 3.1. Only certified responses enter
the incumbent or cut cache. Both levels share one wall-clock deadline.

Constraints (4), (5), and (12) are represented jointly by assignment links,
binary activation, and consecutive position occupancy, as explained below.
Auxiliary cuts and the duration tie-break are explicitly identified in comments.
"""

import math
from collections import OrderedDict
from time import perf_counter

from qg_dpbb.config import SolverConfig
from qg_dpbb.model import Instance, Response
from qg_dpbb.schedule import export_plan


def configure(model):
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Seed = 0
    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9


def remaining(deadline):
    value = deadline - perf_counter()
    if value <= 0:
        raise TimeoutError("Global/follower deadline reached")
    return value


def solve_follower(q, w, gp, env, deadline):
    """Direct order-position-mode MILP, with two exact lexicographic phases."""
    started = perf_counter()
    n = len(q)
    if not n:
        return Response(0, 0, 0, (), 0, perf_counter() - started)
    remaining(deadline)
    with gp.Model(env=env) as model:
        configure(model)
        # (14) Binary order-position-mode decisions for the assigned orders.
        z = model.addVars(n, n, 2, vtype=gp.GRB.BINARY)
        for j in range(n):
            # (11) Each assigned order occupies one position in one mode.
            model.addConstr(gp.quicksum(z[j, r, m] for r in range(n) for m in range(2)) == 1)
        for r in range(n):
            # (12), (13) With n assigned orders, exactly the first n positions
            # are occupied. Restricting the model to these n positions gives
            # these equalities and removes unused trailing positions.
            model.addConstr(gp.quicksum(z[j, r, m] for j in range(n) for m in range(2)) == 1)
        # (9) Processing time t_l, substituted as a linear expression.
        duration = gp.quicksum(
            q[j] * (w.p_slow if m else w.p_fast) * z[j, r, m]
            for j in range(n)
            for r in range(n)
            for m in range(2)
        )
        # (1), (8) Scaled energy. Python r equals the paper's position minus one.
        energy = gp.quicksum(
            q[j] * (w.e_slow if m else w.e_fast) * (w.alpha_den + w.alpha_num * r) * z[j, r, m]
            for j in range(n)
            for r in range(n)
            for m in range(2)
        )
        # (10) The assigned orders must fit within the window duration.
        model.addConstr(duration <= w.length)
        # (7) First phase of the manufacturer's energy-minimizing response.
        model.setObjective(energy)
        model.Params.TimeLimit = remaining(deadline)
        model.optimize()
        if model.Status == gp.GRB.INFEASIBLE:
            return None
        if model.Status != gp.GRB.OPTIMAL:
            raise TimeoutError("Follower energy optimality was not certified")
        optimum_energy = round(model.ObjVal)
        if abs(model.ObjVal - optimum_energy) > 1e-4:
            raise AssertionError("Nonintegral energy from integer data")
        nodes = model.NodeCount
        # Auxiliary tie-break from Section 3.1. Fix the certified minimum energy
        # and minimize duration over its optimal schedules.
        model.addConstr(energy == optimum_energy)
        model.setObjective(duration)
        model.Params.TimeLimit = remaining(deadline)
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise TimeoutError("Follower duration tie-break was not certified")
        selected = [(j, r, m) for j, r, m in z if z[j, r, m].X > 0.5]
        if (
            len(selected) != n
            or len({j for j, r, m in selected}) != n
            or len({r for j, r, m in selected}) != n
        ):
            raise AssertionError("Invalid follower assignment")
        order = tuple(j for j, r, m in sorted(selected, key=lambda item: item[1]))
        slow = sum(1 << j for j, r, m in selected if m)
        actual_energy = sum(
            q[j] * (w.e_slow if m else w.e_fast) * (w.alpha_den + w.alpha_num * r)
            for j, r, m in selected
        )
        actual_time = sum(q[j] * (w.p_slow if m else w.p_fast) for j, r, m in selected)
        if (
            actual_energy != optimum_energy
            or actual_time > w.length
            or abs(actual_time - model.ObjVal) > 1e-4
        ):
            raise AssertionError("Follower objective reconstruction failed")
        return Response(
            actual_energy,
            actual_time,
            slow,
            order,
            int(nodes + model.NodeCount),
            perf_counter() - started,
        )


def response_solution_values(assignment, responses, xkeys, zkeys, ukeys):
    """Encode a complete certified response in the master's original variables."""
    selected = set()
    active = set(assignment)
    for window_index in ukeys:
        ids = [j for j, destination in enumerate(assignment) if destination == window_index]
        if not ids:
            continue
        mask = sum(1 << j for j in ids)
        ans = responses[window_index, mask]
        if sorted(ans.order) != list(range(len(ids))) or not 0 <= ans.slow_mask < 1 << len(ids):
            raise AssertionError("Invalid certified response encoding")
        selected.update(
            (ids[local_j], window_index, rank, (ans.slow_mask >> local_j) & 1)
            for rank, local_j in enumerate(ans.order)
        )
    return (
        [int(assignment[j] == window_index) for j, window_index in xkeys]
        + [int(key in selected) for key in zkeys]
        + [int(window_index in active) for window_index in ukeys]
    )


def solve_gurobi_bilevel(case, settings):
    started = perf_counter()
    deadline = started + settings["exact_time_limit"]
    # Imports and license/environment initialization count toward the time budget.
    import gurobipy as gp

    instance = case if isinstance(case, Instance) else Instance.from_dict(case)
    q, windows, witness = instance.quantities, instance.windows, instance.witness
    n, t = len(q), len(windows)
    if not n:
        raise ValueError("The Gurobi model requires at least one order")
    cache = OrderedDict()
    best_cost, best_assignment, best_responses = math.inf, None, {}
    initial_cost = None
    stats = dict(
        follower_calls=0,
        cache_hits=0,
        follower_seconds=0.0,
        follower_nodes=0,
        callback_candidates=0,
        lazy_cuts=0,
        unique_cut_sets=0,
        leader_nodes=0,
        master_build_seconds=0.0,
        master_seconds=0.0,
        variables=0,
        constraints=0,
        response_submissions=0,
    )
    lower, status, certified = 0, "time_limit", False
    history, cut_sets = [], set()
    bound_history = [dict(seconds=0.0, lower_bound=0)]
    submission_history, master_incumbent_history = [], []
    certificate_seconds = None

    def record_bound(value):
        nonlocal lower
        if value > lower:
            lower = value
            bound_history.append(dict(seconds=perf_counter() - started, lower_bound=lower))

    stopped = None
    callback_error = None
    solver_status = None

    def stop_if_certified(mdl):
        nonlocal stopped, certificate_seconds
        if best_assignment is None:
            return False
        if lower > best_cost:
            raise AssertionError("Global bound exceeds certified incumbent")
        if lower == best_cost:
            stopped = "external_bound_closed"
            certificate_seconds = perf_counter() - started
            mdl.terminate()
            return True
        return False

    with gp.Env(empty=True) as leader_env, gp.Env(empty=True) as follower_env:
        for env in (leader_env, follower_env):
            env.setParam("OutputFlag", 0)
            env.start()

        def get(window_index, mask):
            remaining(deadline)
            key = window_index, mask
            if key in cache:
                stats["cache_hits"] += 1
                cache.move_to_end(key)
                return cache[key]
            if key in best_responses:
                stats["cache_hits"] += 1
                return best_responses[key]
            local_q = tuple(v for j, v in enumerate(q) if mask >> j & 1)
            stats["follower_calls"] += 1
            begin = perf_counter()
            try:
                ans = solve_follower(
                    local_q,
                    windows[window_index],
                    gp,
                    follower_env,
                    min(deadline, begin + settings["follower_time_limit"]),
                )
            finally:
                stats["follower_seconds"] += perf_counter() - begin
            if ans is not None:
                stats["follower_nodes"] += ans.nodes
            if len(cache) >= max(settings["max_cache"], t):
                cache.popitem(last=False)
            cache[key] = ans
            return ans

        def evaluate(assignment):
            nonlocal best_cost, best_assignment, best_responses
            responses, cost = {}, 0
            for window_index, w in enumerate(windows):
                mask = sum(1 << j for j, a in enumerate(assignment) if a == window_index)
                if not mask:
                    continue
                ans = get(window_index, mask)
                if ans is None:
                    return math.inf, {}
                responses[window_index, mask] = ans
                cost += w.fixed + w.rate * ans.time
            if cost < best_cost:
                best_cost, best_assignment, best_responses = (
                    cost,
                    tuple(assignment),
                    responses.copy(),
                )
                history.append(dict(seconds=perf_counter() - started, cost=cost))
            return cost, responses

        try:
            if witness is not None:
                initial_cost, _ = evaluate(witness)
                if not math.isfinite(initial_cost):
                    raise ValueError("Witness must be feasible")
            remaining(deadline)
            build_started = perf_counter()
            with gp.Model(env=leader_env) as model:
                configure(model)
                model.Params.LazyConstraints = 1
                # (6) Binary order assignment x and window activation u (= y_l).
                x = model.addVars(n, t, vtype=gp.GRB.BINARY, name="assignment")
                # (14) Binary position and processing-mode decisions.
                z = model.addVars(n, t, n, 2, vtype=gp.GRB.BINARY, name="position_mode")
                # (6) Domain of the paper's y_l.
                u = model.addVars(t, vtype=gp.GRB.BINARY, name="active")
                duration, energy, upper_energy = {}, {}, {}
                for j in range(n):
                    # (3) Assign each order to exactly one production window.
                    model.addConstr(
                        gp.quicksum(x[j, window_index] for window_index in range(t)) == 1
                    )
                    for window_index in range(t):
                        # (11) Link the order's position/mode to its allocation.
                        model.addConstr(
                            gp.quicksum(
                                z[j, window_index, r, m] for r in range(n) for m in range(2)
                            )
                            == x[j, window_index]
                        )
                for window_index, w in enumerate(windows):
                    occupancy = [
                        gp.quicksum(z[j, window_index, r, m] for j in range(n) for m in range(2))
                        for r in range(n)
                    ]
                    # (4), (5), (12) Equivalent joint representation with (11)
                    # and (13). Binary u bounds occupancy[0] by one, and (13)
                    # bounds every later occupancy by it. Any assigned order
                    # forces u=1, while u=1 forces an assigned order at position 0.
                    model.addConstr(occupancy[0] == u[window_index])
                    for r in range(n - 1):
                        # (13) Occupied positions are consecutive from the first.
                        model.addConstr(occupancy[r + 1] <= occupancy[r])
                    # (9) Substitute the definition of t_l into the constraints
                    # and objective instead of introducing a separate variable.
                    duration[window_index] = gp.quicksum(
                        q[j] * (w.p_slow if m else w.p_fast) * z[j, window_index, r, m]
                        for j in range(n)
                        for r in range(n)
                        for m in range(2)
                    )
                    # (1), (8) Substitute the scaled energy definition E_l.
                    energy[window_index] = gp.quicksum(
                        q[j]
                        * (w.e_slow if m else w.e_fast)
                        * (w.alpha_den + w.alpha_num * r)
                        * z[j, window_index, r, m]
                        for j in range(n)
                        for r in range(n)
                        for m in range(2)
                    )
                    # (10) Activated capacity bound. At u=0, the assignment and
                    # occupancy links already force the duration to zero.
                    model.addConstr(duration[window_index] <= w.length * u[window_index])
                    # Auxiliary valid energy upper bound for conditional cuts.
                    upper_energy[window_index] = (
                        sum(q) * w.e_fast * (w.alpha_den + w.alpha_num * (n - 1))
                    )
                # (2) Platform cost, including fixed fees and duration charges.
                model.setObjective(
                    gp.quicksum(
                        w.fixed * u[window_index] + w.rate * duration[window_index]
                        for window_index, w in enumerate(windows)
                    )
                )
                # Evaluate the supplied allocation with this solver's own exact
                # follower models before installing it as a complete MIP start.
                xkeys, zkeys, ukeys = list(x), list(z), list(u)
                xvars, zvars = [x[key] for key in xkeys], [z[key] for key in zkeys]
                solution_vars = xvars + zvars + [u[key] for key in ukeys]
                if witness is not None:
                    for var, value in zip(
                        solution_vars,
                        response_solution_values(witness, best_responses, xkeys, zkeys, ukeys),
                    ):
                        var.Start = value
                model.update()
                stats.update(
                    variables=model.NumVars,
                    constraints=model.NumConstrs,
                    master_build_seconds=perf_counter() - build_started,
                )
                last_submitted_cost = initial_cost if initial_cost is not None else math.inf

                def callback(mdl, where):
                    nonlocal stopped, callback_error, last_submitted_cost
                    try:
                        if where == gp.GRB.Callback.MIP:
                            bound = mdl.cbGet(gp.GRB.Callback.MIP_OBJBND)
                            if abs(bound) < gp.GRB.INFINITY:
                                record_bound(math.ceil(bound - 1e-5))
                            incumbent = mdl.cbGet(gp.GRB.Callback.MIP_OBJBST)
                            if (
                                abs(incumbent) < gp.GRB.INFINITY
                                and (
                                    not master_incumbent_history
                                    or incumbent < master_incumbent_history[-1]["cost"]
                                )
                            ):
                                master_incumbent_history.append(
                                    dict(seconds=perf_counter() - started, cost=incumbent)
                                )
                            if stop_if_certified(mdl):
                                return
                        remaining(deadline)
                        if where != gp.GRB.Callback.MIPSOL:
                            return
                        stats["callback_candidates"] += 1
                        xv = mdl.cbGetSolution(xvars)
                        assignment = [-1] * n
                        for (j, window_index), value in zip(xkeys, xv):
                            if value > 0.5:
                                if assignment[j] != -1:
                                    raise AssertionError("Multiple assigned windows")
                                assignment[j] = window_index
                        if -1 in assignment:
                            raise AssertionError("Incomplete candidate")
                        # (7) Solve each manufacturer's response to this allocation
                        # to certified optimality, including the duration tie-break.
                        # The resulting plan is a bilevel-feasible incumbent.
                        cost, responses = evaluate(assignment)
                        if not math.isfinite(cost):
                            raise AssertionError("Feasible master has infeasible follower")
                        zv = mdl.cbGetSolution(zvars)
                        candidate_energy = [0] * t
                        for (j, window_index, r, mode), value in zip(zkeys, zv):
                            if value > 0.5:
                                w = windows[window_index]
                                candidate_energy[window_index] += (
                                    q[j]
                                    * (w.e_slow if mode else w.e_fast)
                                    * (w.alpha_den + w.alpha_num * r)
                                )
                        for (window_index, mask), ans in responses.items():
                            if candidate_energy[window_index] < ans.energy:
                                raise AssertionError("Follower optimum exceeds feasible energy")
                            if candidate_energy[window_index] == ans.energy:
                                continue
                            # Auxiliary conditional cut enforcing (7). The binary
                            # Hamming distance is zero exactly when this window
                            # receives the same order set. Then energy <= E*_l
                            # enforces its certified minimum. For another order
                            # set the right-hand side reaches the valid energy
                            # upper bound, so the cut does not exclude that set.
                            difference = gp.quicksum(
                                1 - x[j, window_index] if mask >> j & 1 else x[j, window_index]
                                for j in range(n)
                            )
                            mdl.cbLazy(
                                energy[window_index]
                                <= ans.energy
                                + (upper_energy[window_index] - ans.energy) * difference
                            )
                            stats["lazy_cuts"] += 1
                            cut_sets.add((window_index, mask))
                        # Publish the entire repaired schedule, not just its cost.
                        # cbSetSolution queues it for Gurobi's own feasibility checks.
                        if best_cost < last_submitted_cost:
                            values = response_solution_values(
                                best_assignment, best_responses, xkeys, zkeys, ukeys
                            )
                            mdl.cbSetSolution(solution_vars, values)
                            last_submitted_cost = best_cost
                            stats["response_submissions"] += 1
                            submission_history.append(
                                dict(seconds=perf_counter() - started, cost=best_cost)
                            )
                        # Certification and all required lazy cuts precede termination.
                        stop_if_certified(mdl)
                    except TimeoutError:
                        stopped = (
                            "time_limit" if perf_counter() >= deadline else "follower_time_limit"
                        )
                        mdl.terminate()
                    except Exception as exc:
                        callback_error = exc
                        mdl.terminate()

                model.Params.TimeLimit = remaining(deadline)
                solve_started = perf_counter()
                model.optimize(callback)
                stats["master_seconds"] = perf_counter() - solve_started
                stats["leader_nodes"] = model.NodeCount
                solver_status = model.Status
                if callback_error is not None:
                    raise callback_error
                if stopped == "external_bound_closed":
                    status, certified = "optimal", True
                elif stopped is not None:
                    # An interrupted MIPSOL may not have been checked. Do not use
                    # its incumbent/status/final bound as a bilevel certificate.
                    status = stopped
                else:
                    bound = model.ObjBound
                    if abs(bound) < gp.GRB.INFINITY:
                        record_bound(math.ceil(bound - 1e-5))
                    if model.Status == gp.GRB.OPTIMAL:
                        if best_assignment is None or abs(model.ObjVal - best_cost) > 1e-4:
                            raise AssertionError(
                                "Master optimum disagrees with certified response cost"
                            )
                        record_bound(best_cost)
                        status, certified = "optimal", True
                        certificate_seconds = perf_counter() - started
                    elif model.Status == gp.GRB.INFEASIBLE:
                        status, certified = "infeasible", True
                        certificate_seconds = perf_counter() - started
                    else:
                        status = (
                            "time_limit"
                            if model.Status == gp.GRB.TIME_LIMIT
                            else "solver_status_" + str(model.Status)
                        )
        except TimeoutError:
            status = "time_limit" if perf_counter() >= deadline else "follower_time_limit"

    seconds = perf_counter() - started
    termination_reason = stopped or (
        "solver_optimal" if solver_status == gp.GRB.OPTIMAL else status
    )
    if best_assignment is not None and lower > best_cost:
        raise AssertionError("Global bound exceeds certified incumbent")
    if best_assignment is not None and lower == best_cost:
        certified, status = True, "optimal"
        if certificate_seconds is None:
            certificate_seconds = seconds
            termination_reason = "external_bound_closed_at_exit"
    plan = None
    if best_assignment is not None:
        plan = export_plan(
            instance,
            best_assignment,
            lambda window_index, mask: best_responses[window_index, mask],
        )
        if sum(p["cost"] for p in plan) != best_cost:
            raise AssertionError("Exported schedule cost differs from certified cost")
    stats["unique_cut_sets"] = len(cut_sets)
    cost = best_cost if best_assignment is not None else None
    return dict(
        method="gurobi_bilevel",
        status=status,
        seconds=seconds,
        cost=cost,
        lower_bound=None if status == "infeasible" else lower,
        bound_gap_pct=(100 * (cost - lower) / cost if cost else (0 if cost == 0 else None)),
        global_certified=certified,
        certificate=(
            "gurobi_infeasible"
            if status == "infeasible"
            else "gurobi_external_bounds"
            if termination_reason.startswith("external_bound_closed")
            else "gurobi_lazy_energy"
            if certified
            else None
        ),
        termination_reason=termination_reason,
        certificate_seconds=certificate_seconds,
        followers_certified=plan is not None,
        initial_cost=initial_cost,
        assignment=best_assignment,
        schedule=plan,
        incumbent_history=history,
        lower_bound_history=bound_history,
        submission_history=submission_history,
        master_incumbent_history=master_incumbent_history,
        solver_status=solver_status,
        cache_entries=len(cache),
        gurobi_version=".".join(map(str, gp.gurobi.version())),
        **stats,
    )


def solve_gurobi(instance: Instance | dict, time_limit: float = 60.0) -> dict:
    """Solve one instance with Gurobi using a shared leader/follower time limit.

    The optional witness is an order-to-window allocation, with zero-based window
    indices. Its follower schedules are certified before it becomes a MIP start.
    Without a witness, the master searches for its first candidate allocation.
    """
    if isinstance(instance, dict):
        instance = Instance.from_dict(instance)
    if not isinstance(instance, Instance):
        raise TypeError("instance must be an Instance or its serialized dictionary")
    config = SolverConfig(time_limit=time_limit)
    settings = dict(
        exact_time_limit=config.time_limit,
        follower_time_limit=config.time_limit,
        max_cache=config.response_cache_entries,
    )
    return solve_gurobi_bilevel(instance, settings)


if __name__ == "__main__":
    from qg_dpbb.cli import run_cli

    run_cli(solve_gurobi, method="Gurobi")
