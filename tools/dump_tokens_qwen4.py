#!/usr/bin/env python3
"""Reference chat renderings for Qwen4's template (tests/tokens_qwen4.json).

DEV ONLY.  Not part of the build.

Renders each conversation with the chat_template.jinja of a Qwen4 35B-A3B
model directory, through transformers, and records the token ids.
tests/test_chat_qwen4.c holds the engine's C rendering of the template to
them.

    tools/venv/bin/python tools/dump_tokens_qwen4.py <model-dir> tests/tokens_qwen4.json

The model directory needs tokenizer.json, tokenizer_config.json and
chat_template.jinja; the weights are not read.

Each case's "kwargs" are the template's arguments.  The engine's arguments
for the same case are in tests/test_chat_qwen4.c: the engine's effort levels
are xhigh, medium and low, and it renders medium as Qwen4's "high".
"""
import json
import sys

from transformers import AutoTokenizer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Command."}},
                "required": ["command"],
            },
        },
    },
]

CALLS = [
    {"id": "call_1", "type": "function",
     "function": {"name": "read", "arguments": {"path": "/tmp/a.txt"}}},
    {"id": "call_2", "type": "function",
     "function": {"name": "bash", "arguments": {"command": "ls -la\nwc -l a.txt"}}},
]

CHATS = [
    {
        "name": "simple",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "kwargs": {"reasoning_effort": "xhigh"},
    },
    {
        "name": "high_effort",
        "messages": [{"role": "user", "content": "Hi"}],
        "kwargs": {"reasoning_effort": "high"},
    },
    {
        # The template's own default is high: the same ids as high_effort.
        "name": "default_effort",
        "messages": [{"role": "user", "content": "Hi"}],
        "kwargs": {},
    },
    {
        "name": "low_effort",
        "messages": [{"role": "user", "content": "Hi"}],
        "kwargs": {"reasoning_effort": "low"},
    },
    {
        "name": "no_thinking",
        "messages": [{"role": "user", "content": "Hi"}],
        "kwargs": {"enable_thinking": False},
    },
    {
        # System and user content is not trimmed.
        "name": "with_system",
        "messages": [
            {"role": "system", "content": "  You are terse.\n"},
            {"role": "user", "content": "Hi \n"},
        ],
        "kwargs": {"reasoning_effort": "xhigh"},
    },
    {
        "name": "with_tools",
        "messages": [{"role": "user", "content": "Read /tmp/a.txt"}],
        "kwargs": {"reasoning_effort": "xhigh", "tools": TOOLS},
    },
    {
        "name": "tools_and_system",
        "messages": [
            {"role": "system", "content": "Be careful."},
            {"role": "user", "content": "Read /tmp/a.txt"},
        ],
        "kwargs": {"reasoning_effort": "xhigh", "tools": TOOLS},
    },
    {
        "name": "multi_turn",
        "messages": [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": " First answer\n", "reasoning_content": "\nthinking here\n"},
            {"role": "user", "content": "Second question"},
        ],
        "kwargs": {"reasoning_effort": "xhigh"},
    },
    {
        "name": "multi_turn_no_reasoning",
        "messages": [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Second question"},
        ],
        "kwargs": {"reasoning_effort": "xhigh"},
    },
    {
        "name": "multi_turn_no_thinking",
        "messages": [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Second question"},
        ],
        "kwargs": {"enable_thinking": False},
    },
    {
        # Two calls after an answer, and their results as two tool turns.
        "name": "tool_round",
        "messages": [
            {"role": "user", "content": "Read /tmp/a.txt"},
            {"role": "assistant", "content": "Reading it.", "reasoning_content": "I need the file.",
             "tool_calls": CALLS},
            {"role": "tool", "tool_call_id": "call_1", "content": "line one\nline two"},
            {"role": "tool", "tool_call_id": "call_2", "content": "2 a.txt"},
        ],
        "kwargs": {"reasoning_effort": "xhigh", "tools": TOOLS},
    },
    {
        # A call with no answer before it.
        "name": "tool_round_no_content",
        "messages": [
            {"role": "user", "content": "Read /tmp/a.txt"},
            {"role": "assistant", "content": "", "tool_calls": CALLS[:1]},
            {"role": "tool", "tool_call_id": "call_1", "content": "line one"},
            {"role": "assistant", "content": "It has one line."},
            {"role": "user", "content": "Thanks"},
        ],
        "kwargs": {"reasoning_effort": "low", "tools": TOOLS},
    },
]

tok = AutoTokenizer.from_pretrained(sys.argv[1])
chats = []
for chat in CHATS:
    text = tok.apply_chat_template(chat["messages"], tokenize=False, add_generation_prompt=True,
                                   **chat["kwargs"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    chats.append({"name": chat["name"], "text": text, "ids": ids})
json.dump({"chats": chats}, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
print(f"{len(chats)} chats")
