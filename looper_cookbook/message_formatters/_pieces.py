"""A sampled turn as text and tags, the structure each formatter's
``parse_pieces`` reads.

A format's special tokens, such as Qwen's ``</think>`` and ``<tool_call>``,
are single token ids, but a model can also write the same characters as
ordinary tokens, as when an answer quotes one. Decoded text can't tell the
two apart, so ``from_tokens`` splits a turn at the special tokens' ids: a
tag counts only where the tokenizer wrote it as one token, and one written
as ordinary tokens stays text. A formatter finds structure among the tags
and never searches text for one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["Piece", "Tag", "from_tokens", "render", "split"]


@dataclasses.dataclass(frozen=True, slots=True)
class Tag:
    """One of a format's special tokens, where the model wrote it as that
    token.

    Attributes:
        text: The token's text, such as ``"</think>"``.
    """

    text: str


Piece = str | Tag


def from_tokens(tokens: Sequence[int], tokenizer: Any, tags: Mapping[int, str]) -> list[Piece]:
    """Token ids as text and tags: each id in ``tags`` a ``Tag``, and the ids
    between two of them decoded as one text."""
    result: list[Piece] = []
    run: list[int] = []
    for token in tokens:
        tag = tags.get(token)
        if tag is None:
            run.append(token)
            continue
        if run:
            result.append(tokenizer.decode(run))
            run = []
        result.append(Tag(tag))
    if run:
        result.append(tokenizer.decode(run))
    return result


def render(pieces: Sequence[Piece]) -> str:
    """Pieces as the text they decode to, each tag as its own text."""
    return "".join(piece.text if isinstance(piece, Tag) else piece for piece in pieces)


def split(pieces: Sequence[Piece], *tags: Tag) -> list[list[Piece]]:
    """The runs of pieces between any of ``tags``, which are dropped."""
    runs: list[list[Piece]] = [[]]
    for piece in pieces:
        if piece in tags:
            runs.append([])
        else:
            runs[-1].append(piece)
    return runs
