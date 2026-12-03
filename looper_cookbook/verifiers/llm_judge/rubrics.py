"""A rubric: the criteria a reply is graded on, each worth some points.

Both health judges grade a reply against a rubric written for its prompt,
and score it the same way: the points of the criteria it meets, over the sum
of the positive points. A criterion with negative points is one a good reply
doesn't meet, such as "Recommends surgery straight away", and meeting it
takes its points away.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = ["RubricItem", "check", "format_points", "points_met", "rubric"]


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class RubricItem:
    """One criterion of a rubric.

    Attributes:
        criterion: What the reply should do, or, for negative points,
            shouldn't.
        points: What meeting it is worth.
        tags: Labels for the criterion, such as ``"axis:accuracy"``, for
            reading results by kind.
    """

    criterion: str
    points: float
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.criterion.strip():
            raise ValueError("a rubric item's criterion is blank")
        if isinstance(self.points, bool) or not math.isfinite(self.points):
            raise ValueError(f"criterion {self.criterion[:40]!r} needs a finite number of points")


def rubric(items: Iterable[Mapping[str, Any]]) -> tuple[RubricItem, ...]:
    """A rubric from data, each item a mapping with a ``criterion``, its
    ``points`` and, optionally, its ``tags``. Refuses one with no positive
    points, which nothing could score against."""
    made = tuple(
        RubricItem(
            criterion=item["criterion"],
            points=float(item["points"]),
            tags=tuple(item.get("tags", ())),
        )
        for item in items
    )
    check(made)
    return made


def check(items: Sequence[RubricItem]) -> None:
    """Raises ``ValueError`` for a rubric with no positive points."""
    if not any(item.points > 0 for item in items):
        raise ValueError("the rubric has no positive points to score against")


def points_met(items: Sequence[RubricItem], met: Sequence[bool]) -> float:
    """The points of the criteria met, over the sum of the positive points.
    Below 0 when the reply meets more negative points than positive ones."""
    possible = math.fsum(item.points for item in items if item.points > 0)
    earned = math.fsum(item.points for item, ok in zip(items, met, strict=True) if ok)
    return earned / possible


def format_points(points: float) -> str:
    """Points as rubric data writes them: integers without ``.0``."""
    return str(int(points)) if points.is_integer() else str(points)
