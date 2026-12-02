"""Shared schedule export and arithmetic validation, independent of algorithms."""

from .model import Instance


def export_plan(instance: Instance, assignment, get_response):
    """Reconstruct an allocation from certified responses without solving again."""
    if len(assignment) != len(instance.quantities):
        raise AssertionError("Incomplete allocation during export")
    plan = []
    for index, window in enumerate(instance.windows):
        ids = [job for job, target in enumerate(assignment) if target == index]
        if not ids:
            continue
        answer = get_response(index, sum(1 << job for job in ids))
        if (
            answer is None
            or sorted(answer.order) != list(range(len(ids)))
            or answer.slow_mask < 0
            or answer.slow_mask >> len(ids)
        ):
            raise AssertionError("Invalid follower decisions during export")
        opening = instance.openings[index]
        cursor, energy, sequence = opening, 0, []
        for position, local_job in enumerate(answer.order):
            job = ids[local_job]
            slow = bool(answer.slow_mask >> local_job & 1)
            duration = instance.quantities[job] * (window.p_slow if slow else window.p_fast)
            energy += (
                instance.quantities[job]
                * (window.e_slow if slow else window.e_fast)
                * (window.alpha_den + window.alpha_num * position)
            )
            sequence.append(
                dict(
                    job=job,
                    quantity=instance.quantities[job],
                    mode="S" if slow else "F",
                    position=position + 1,
                    start=cursor,
                    end=cursor + duration,
                    duration=duration,
                )
            )
            cursor += duration
        if (energy, cursor - opening) != (
            answer.energy,
            answer.time,
        ) or answer.time > window.length:
            raise AssertionError("Follower objective reconstruction failed")
        plan.append(
            dict(
                window=index,
                manufacturer=instance.manufacturers[index],
                window_open=opening,
                window_close=opening + window.length,
                start=opening,
                end=cursor,
                duration=answer.time,
                energy=answer.energy / window.alpha_den,
                cost=window.fixed + window.rate * answer.time,
                follower_certified=True,
                sequence=sequence,
            )
        )
    if sorted(item["job"] for row in plan for item in row["sequence"]) != list(
        range(len(assignment))
    ):
        raise AssertionError("Export must cover each order exactly once")
    return plan
