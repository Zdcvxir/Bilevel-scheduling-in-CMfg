"""Immutable input and response types for the exact bilevel model.

Energy values are integers scaled by ``Window.alpha_den``. Processing times,
quantities, and window parameters are integers; booleans are not valid integers.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass


def validate_quantities(quantities):
    """Return quantities as a tuple, rejecting nonpositive or noninteger values."""
    try:
        quantities = tuple(quantities)
    except TypeError as error:
        raise ValueError(
            "Order quantities must be a sequence of positive integers",
        ) from error
    if any(type(quantity) is not int or quantity <= 0 for quantity in quantities):
        raise ValueError("Order quantities must be positive integers")
    return quantities


@dataclass(frozen=True)
class Window:
    """A production window with fast and slow processing modes.

    The fast mode uses less time and more energy per unit. ``alpha_num`` over
    ``alpha_den`` is the position-dependent energy deterioration coefficient.
    ``fixed`` and ``rate`` are upper-level time-cost parameters.
    """

    length: int
    p_fast: int
    p_slow: int
    e_fast: int
    e_slow: int
    alpha_num: int = 5
    alpha_den: int = 100
    fixed: int = 0
    rate: int = 1

    def __post_init__(self):
        for field, value in self.__dict__.items():
            if type(value) is not int:
                raise ValueError(f"Window {field} must be an integer")
        if not (
            self.length >= 0
            and 0 < self.p_fast < self.p_slow
            and 0 < self.e_slow < self.e_fast
            and self.alpha_num >= 0
            and self.alpha_den > 0
            and self.fixed >= 0
            and self.rate >= 0
        ):
            raise ValueError(
                "Invalid window parameters: require nonnegative length, "
                "alpha_num, fixed and rate; positive alpha_den; "
                "0 < p_fast < p_slow and 0 < e_slow < e_fast"
            )


@dataclass(frozen=True)
class Response:
    """A follower schedule minimizing scaled energy, then processing time."""

    energy: int
    time: int
    slow_mask: int
    order: tuple[int, ...]
    nodes: int
    seconds: float


@dataclass(frozen=True)
class Instance:
    """A validated collection of orders and nonoverlapping production windows."""

    quantities: tuple[int, ...]
    windows: tuple[Window, ...]
    manufacturers: tuple[int, ...] = ()
    openings: tuple[int, ...] = ()
    name: str = "instance"
    witness: tuple[int, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "quantities", validate_quantities(self.quantities))
        try:
            windows = tuple(self.windows)
            manufacturers = tuple(self.manufacturers)
            openings = tuple(self.openings)
        except TypeError as error:
            raise ValueError(
                "Windows, manufacturers and openings must be sequences",
            ) from error
        if not windows or any(not isinstance(window, Window) for window in windows):
            raise ValueError("Instance windows must contain at least one Window")
        window_count = len(windows)
        manufacturers = manufacturers or tuple(range(window_count))
        openings = openings or (0,) * window_count
        for field, values in (("manufacturers", manufacturers), ("openings", openings)):
            if len(values) != window_count:
                raise ValueError(f"Instance {field} must have one entry per window")
            if any(type(value) is not int or value < 0 for value in values):
                raise ValueError(f"Instance {field} must contain nonnegative integers")
        if not isinstance(self.name, str):
            raise ValueError("Instance name must be a string")
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "manufacturers", manufacturers)
        object.__setattr__(self, "openings", openings)
        previous_close = {}
        for index in sorted(range(window_count), key=lambda i: openings[i]):
            window = windows[index]
            if window.length == 0:
                continue
            manufacturer = manufacturers[index]
            if openings[index] < previous_close.get(manufacturer, 0):
                raise ValueError(
                    "Windows assigned to the same manufacturer must not overlap",
                )
            previous_close[manufacturer] = openings[index] + window.length
        if self.witness is not None:
            try:
                witness = tuple(self.witness)
            except TypeError as error:
                raise ValueError(
                    "Witness must be a sequence of window indices",
                ) from error
            if len(witness) != len(self.quantities) or any(
                type(index) is not int or not 0 <= index < window_count for index in witness
            ):
                raise ValueError(
                    "Witness must assign each order to a valid window index",
                )
            object.__setattr__(self, "witness", witness)

    @classmethod
    def from_dict(cls, data):
        """Read current field names or legacy ``q/manufacturer/opening/id`` JSON."""
        if not isinstance(data, Mapping):
            raise TypeError("Instance data must be a mapping")
        if "windows" not in data or not ({"quantities", "q"} & set(data)):
            raise ValueError("Instance data must explicitly provide quantities and windows")
        if "quantities" in data and "q" in data and tuple(data["quantities"]) != tuple(data["q"]):
            raise ValueError("Conflicting quantities and q fields")
        windows = tuple(
            window if isinstance(window, Window) else Window(**window) for window in data["windows"]
        )
        return cls(
            quantities=data.get("quantities", data.get("q", ())),
            windows=windows,
            manufacturers=data.get("manufacturers", data.get("manufacturer", ())),
            openings=data.get("openings", data.get("opening", ())),
            name=data.get("name", data.get("id", "instance")),
            witness=data.get("witness"),
        )

    def to_dict(self):
        """Return JSON-ready legacy field names for existing experiment tools."""
        result = {
            "id": self.name,
            "q": list(self.quantities),
            "windows": [asdict(window) for window in self.windows],
            "manufacturer": list(self.manufacturers),
            "opening": list(self.openings),
        }
        if self.witness is not None:
            result["witness"] = list(self.witness)
        return result
