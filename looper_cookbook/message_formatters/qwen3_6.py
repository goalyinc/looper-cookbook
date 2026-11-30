"""Qwen3.6's message format: ``Qwen/Qwen3.6-35B-A3B``.

It is Qwen3.6's chat template written out, from `Qwen3.6-35B-A3B's
chat_template.jinja
<https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/chat_template.jinja>`_.
It keeps Qwen3.5's format (``qwen3_5.py``) and changes these parts:

- **Reasoning can be kept in history.** With ``preserve_thinking`` on, every
  assistant turn has its ``<think>`` block, wherever it stands. Off, the
  default, only the turns after the last user question do, as in Qwen3.5.
- **A tool call's argument** that is not a string is JSON: ``true`` and
  ``null``, where Qwen3.5 writes ``True`` and ``None``.
"""

from __future__ import annotations

import json
from typing import Any

from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter

__all__ = ["Qwen3_6MessageFormatter"]


class Qwen3_6MessageFormatter(Qwen3_5MessageFormatter):
    """Qwen3.6's format.

    Args:
        tokenizer: A Qwen3.6 model's tokenizer.
        enable_thinking: Whether the model is prompted to reason before it
            answers, as in Qwen3.5.
        preserve_thinking: Whether the turns before the last user question
            keep their ``<think>`` blocks.
    """

    def __init__(
        self, tokenizer: Any, *, enable_thinking: bool = True, preserve_thinking: bool = False
    ) -> None:
        super().__init__(tokenizer, enable_thinking=enable_thinking)
        self.preserve_thinking = preserve_thinking

    def _keeps_thinking(self, after_query: bool) -> bool:
        return self.preserve_thinking or after_query

    def _argument(self, value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
