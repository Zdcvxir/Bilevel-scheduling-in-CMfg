"""Validated solver settings, independent of instance generation and file I/O."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class SolverConfig:
    time_limit: float = 7200.0
    initial_seconds: float = 10.0
    initial_fraction: float = 0.05
    lower_cache_entries: int = 200_000
    response_cache_entries: int = 200_000
    upper_cache_entries: int = 200_000
    allocation_cache_entries: int = 200_000
    combined_range_tables: int = 32

    def __post_init__(self):
        for name in ("time_limit", "initial_seconds", "initial_fraction"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if self.time_limit <= 0 or self.initial_seconds < 0 or not 0 <= self.initial_fraction <= 1:
            raise ValueError("Invalid time or initialization budget")
        for name in (
            "lower_cache_entries",
            "response_cache_entries",
            "upper_cache_entries",
            "allocation_cache_entries",
            "combined_range_tables",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError("Solver settings must be a mapping")
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown solver settings: {sorted(unknown)}")
        return cls(**values)

    @property
    def initialization_budget(self):
        return min(self.initial_seconds, self.initial_fraction * self.time_limit)
