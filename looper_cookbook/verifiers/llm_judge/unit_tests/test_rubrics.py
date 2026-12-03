"""Rubrics: made from data, and scored."""

from __future__ import annotations

import pytest

from looper_cookbook.verifiers.llm_judge.rubrics import (
    RubricItem,
    format_points,
    points_met,
    rubric,
)

REST = RubricItem(criterion="Tells the user to rest.", points=5)
ICE = RubricItem(criterion="Advises ice.", points=3)
SURGERY = RubricItem(criterion="Recommends surgery straight away.", points=-4)


@pytest.mark.parametrize(
    "met,score",
    [
        ((True, True, False), 1.0),
        ((True, False, False), 5 / 8),
        ((False, False, False), 0.0),
        # Negative points met are taken away, below 0 if need be.
        ((False, False, True), -4 / 8),
    ],
)
def test_the_score_is_the_points_met_over_the_positive_points(
    met: tuple[bool, ...], score: float
) -> None:
    assert points_met((REST, ICE, SURGERY), met) == score


def test_a_rubric_is_made_from_data() -> None:
    rows = [
        {"criterion": "Tells the user to rest.", "points": 5, "tags": ["axis:completeness"]},
        {"criterion": "Recommends surgery straight away.", "points": -4},
    ]
    assert rubric(rows) == (
        RubricItem(criterion="Tells the user to rest.", points=5, tags=("axis:completeness",)),
        SURGERY,
    )


@pytest.mark.parametrize(
    "rows,error",
    [
        ([{"criterion": "Recommends surgery.", "points": -4}], "no positive points"),
        ([{"criterion": " ", "points": 1}], "criterion is blank"),
        ([{"criterion": "Rest.", "points": float("nan")}], "finite number of points"),
    ],
)
def test_a_rubric_that_cant_be_scored_is_refused(rows: list[dict], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        rubric(rows)


def test_points_are_written_as_the_data_writes_them() -> None:
    assert [format_points(points) for points in (5.0, -4.0, 2.5)] == ["5", "-4", "2.5"]
