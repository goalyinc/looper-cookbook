"""What Qwen3.6's format changes of Qwen3.5's, token by token. The rest is
tested in ``test_qwen3_5.py``."""

from __future__ import annotations

from looper_cookbook.message_formatters.qwen3_6 import Qwen3_6MessageFormatter
from looper_cookbook.message_formatters.unit_tests.tokenizers import pieces

START, END = "<|im_start|>", "<|im_end|>"
THINK, END_THINK = "<think>", "</think>"

CONVERSATION = [
    {"role": "user", "content": "What is 6 times 7?"},
    {"role": "assistant", "reasoning_content": "6 * 7 = 42.", "content": "42"},
    {"role": "user", "content": "And 6 times 8?"},
    {"role": "assistant", "content": "48"},
    {"role": "user", "content": "And 6 times 9?"},
]


def test_history_loses_its_think_blocks_by_default(qwen_tokenizer) -> None:
    formatter = Qwen3_6MessageFormatter(qwen_tokenizer)
    prompt = pieces(qwen_tokenizer, formatter.build_generation_prompt(CONVERSATION))
    assert prompt[4:8] == [START, "assistant\n42", END, "\n"]
    assert prompt.count(THINK) == 1


def test_preserve_thinking_keeps_every_turns_think_block(qwen_tokenizer) -> None:
    formatter = Qwen3_6MessageFormatter(qwen_tokenizer, preserve_thinking=True)
    prompt = pieces(qwen_tokenizer, formatter.build_generation_prompt(CONVERSATION))
    reasoned = [START, "assistant\n", THINK, "\n6 * 7 = 42.\n", END_THINK, "\n\n42", END, "\n"]
    assert prompt[4:12] == reasoned
    # A turn that did not reason keeps an empty block.
    assert prompt[16:24] == [START, "assistant\n", THINK, "\n\n", END_THINK, "\n\n48", END, "\n"]


def test_a_think_block_written_inline_is_reasoning_as_in_qwen3_5(qwen_tokenizer) -> None:
    formatter = Qwen3_6MessageFormatter(qwen_tokenizer)
    inline = {"role": "assistant", "content": "<think>6 * 7 = 42.</think>42"}
    assert formatter.format_response(inline) == "6 * 7 = 42.\n</think>\n\n42<|im_end|>"


def test_an_argument_that_is_not_a_string_is_json(qwen_tokenizer) -> None:
    formatter = Qwen3_6MessageFormatter(qwen_tokenizer, enable_thinking=False)
    arguments = {"city": "Paris", "hourly": True, "units": None, "days": 2}
    turn = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "weather", "arguments": arguments}}
        ],
    }
    response = formatter.format_response(turn)
    assert response == (
        "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n"
        "<parameter=hourly>\ntrue\n</parameter>\n<parameter=units>\nnull\n</parameter>\n"
        "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    properties = {
        "city": {"type": "string"},
        "hourly": {"type": "boolean"},
        "units": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "days": {"type": "integer"},
    }
    tool = {
        "type": "function",
        "function": {"name": "weather", "parameters": {"properties": properties}},
    }
    sampled = qwen_tokenizer(response)["input_ids"]
    assert formatter.parse_response(sampled, [tool]) == (turn, True)
