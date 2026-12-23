"""The tool contract.

One rule shapes everything here: **a tool failure is a result, not an exception.**

When the guardrail rejects a query, the agent needs to see *why*, in a form it can act
on, so that its single recovery attempt is a repair rather than a re-roll. A raised
exception either crashes the loop or gets stringified into something the model cannot
parse. So every tool returns a :class:`ToolResult`, and failures carry a machine-readable
``error_code`` -- the same codes the SQL guardrail already emits.

The loop grants exactly one recovery attempt per tool call. Two consecutive failures of
the same tool escalate to the user. An agent that retries a failing tool indefinitely is
the single most expensive bug in this class of system.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = ["Tool", "ToolResult", "ToolSpec"]


def _numbers_in(payload: Any) -> list[float]:
    """Every number in a nested payload. ``True`` is not the number 1."""
    if isinstance(payload, bool):
        return []
    if isinstance(payload, (int, float)):
        return [float(payload)]
    if isinstance(payload, dict):
        payload = list(payload.values())
    if isinstance(payload, (list, tuple)):
        return [number for item in payload for number in _numbers_in(item)]
    return []


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """What the model is told about a tool. Serialized into the request's tool schema."""

    name: str
    description: str
    input_schema: dict[str, Any]

    def as_anthropic(self) -> dict[str, Any]:
        """Render in the Anthropic tool-use shape."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def as_openai(self) -> dict[str, Any]:
        """Render in the OpenAI function-calling shape."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolResult:
    """The outcome of one tool call.

    ``content`` is what the model reads. ``data`` is the structured payload the rest of
    the system reads -- in particular :mod:`campaign_copilot.grounding`, which will not
    let the agent state a number that does not appear in some ``data`` here.
    """

    ok: bool
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    grounds_numbers: bool = True
    #: The only numbers this result licenses, when the tool knows exactly which they are.
    #: ``None`` means every number in ``data``.
    evidence: tuple[float, ...] | None = None

    @classmethod
    def failure(cls, code: str, message: str) -> ToolResult:
        """Build a failure the model can repair from."""
        return cls(ok=False, content=f"{code}: {message}", error_code=code)

    @classmethod
    def success(cls, content: str, **data: Any) -> ToolResult:
        """Build a success carrying a structured payload."""
        return cls(ok=True, content=content, data=data)

    @classmethod
    def table(
        cls,
        content: str,
        *,
        sql: str,
        columns: list[str],
        rows: list[list[Any]],
        unlicensed: frozenset[int] = frozenset(),
        **metadata: Any,
    ) -> ToolResult:
        """Build the result of a query, licensing only cells the warehouse supplied.

        ``row_count`` is metadata and licenses nothing. It used to: a query with ``LIMIT 4120``
        returned 4,120 rows, and "we had 4,120 customers" shipped (docs/AUDIT.md, R11-4). Nor
        do the ``unlicensed`` columns, which the SQL guardrail traced to something other than
        a warehouse column.
        """
        cells = (v for row in rows for i, v in enumerate(row) if i not in unlicensed)
        return cls(
            ok=True,
            content=content,
            data={
                "sql": sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                **metadata,
            },
            evidence=tuple(_numbers_in(list(cells))),
        )

    @classmethod
    def reference(cls, content: str, **data: Any) -> ToolResult:
        """Build a success that licenses no numbers.

        Retrieval returns *documents*. A memo that says "ROAS was 4.2x last quarter" does
        not entitle the agent to state 4.2 as a current fact -- only a query that computed
        it does. Grounding a claim in retrieved prose is how a RAG system launders a stale
        number into a fresh answer.
        """
        return cls(ok=True, content=content, data=data, grounds_numbers=False)

    def as_message_content(self) -> str:
        """What gets appended to the conversation as the tool's turn."""
        return self.content

    def numeric_facts(self) -> list[float]:
        """Every number this result licenses the agent to state.

        Walks ``data`` recursively so a nested result set still grounds its own values.
        Booleans are excluded: ``True`` is not the number 1 in any answer worth checking.
        Results built with :meth:`reference` license nothing, and results built with
        :meth:`table` license the cells that came from the warehouse.
        """
        if not self.grounds_numbers:
            return []
        if self.evidence is not None:
            return list(self.evidence)
        return _numbers_in(self.data)

    def __str__(self) -> str:
        """Compact rendering for logs and traces."""
        status = "ok" if self.ok else f"error[{self.error_code}]"
        return f"<ToolResult {status} {json.dumps(self.content[:80])}>"


@runtime_checkable
class Tool(Protocol):
    """Anything the agent may call.

    ``spec`` is a read-only property rather than an instance attribute so that a tool can
    declare it as a `ClassVar` -- which is what it is, metadata about the class -- and so
    that a wrapper (the eval recorder) can delegate it.
    """

    @property
    def spec(self) -> ToolSpec:
        """Describe the tool to the model."""
        ...

    def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool. Must not raise for expected failures."""
        ...
