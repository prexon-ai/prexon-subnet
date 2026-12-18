"""Conversations stored in instruction datasets, as the chat messages a prompt is made of."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any

# Role names across the datasets (ShareGPT's "human"/"gpt", tool results as "function").
ROLES = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}
THINK = re.compile(r"<think>.*?</think>\s*", re.S)
TEMPLATE_CHARS = 100


class Unusable(ValueError):
    """A row the model can't be shown as it is: images, unknown roles, broken tool calls."""


def _parsed(value: Any) -> Any:
    """A value some datasets store as JSON text and others as a Python literal."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise Unusable("unreadable value") from exc


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # message parts: text only
        texts = []
        for part in content:
            if (
                not isinstance(part, dict)
                or part.get("type", "text") != "text"
                or part.get("image")
            ):
                raise Unusable("not text")
            texts.append(part.get("text") or "")
        return "".join(texts)
    raise Unusable("not text")


def _tool_calls(value: Any) -> list[dict[str, Any]]:
    calls = _parsed(value) if value else []
    if not isinstance(calls, list):
        raise Unusable("tool calls are not a list")
    result = []
    for call in calls:
        function = call.get("function", call) if isinstance(call, dict) else None
        if not isinstance(function, dict) or not function.get("name"):
            raise Unusable("tool call without a name")
        arguments = _parsed(function.get("arguments") or {})
        if not isinstance(arguments, dict):
            raise Unusable("tool call arguments are not an object")
        result.append(
            {"type": "function", "function": {"name": function["name"], "arguments": arguments}}
        )
    return result


def messages(value: Any) -> list[dict[str, Any]]:
    """A stored conversation as chat messages. Empty system messages and the reasoning other
    models wrote before their answers are dropped: the target writes its own."""
    rows = _parsed(value)
    if not isinstance(rows, list):
        raise Unusable("not a conversation")
    result: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise Unusable("not a message")
        role = ROLES.get(str(row.get("role", row.get("from", ""))).lower())
        if role is None:
            raise Unusable("unknown role")
        text = _text(row["content"] if "content" in row else row.get("value"))
        if role == "system" and not text.strip():
            continue
        message: dict[str, Any] = {"role": role, "content": text}
        if role == "assistant":
            message["content"] = THINK.sub("", text).strip()
            calls = _tool_calls(row.get("tool_calls"))
            if calls:
                message["tool_calls"] = calls
        result.append(message)
    return result


def tools(value: Any) -> list[dict[str, Any]]:
    found = _parsed(value) if value else []
    if not isinstance(found, list) or not all(isinstance(t, dict) for t in found):
        raise Unusable("tools are not a list of objects")
    return found


def cut_points(conversation: list[dict[str, Any]]) -> list[int]:
    """Where a prompt may end: after a user message or a tool's answer, with text."""
    return [
        i
        for i, m in enumerate(conversation)
        if m["role"] in ("user", "tool") and m["content"].strip()
    ]


def template(conversation: list[dict[str, Any]], value: Any = None) -> str:
    """What rows copied from one script share: the opening of the first user message, or a
    column's value up to "__" (one agent task, run several times)."""
    if value is not None:
        key = str(value).split("__")[0]
    else:
        first = next(
            (m["content"] for m in conversation if m["role"] == "user" and m["content"].strip()),
            "",
        )
        key = re.sub(r"\s+", " ", first).strip().lower()[:TEMPLATE_CHARS]
    return hashlib.sha256(key.encode()).hexdigest()[:16]
