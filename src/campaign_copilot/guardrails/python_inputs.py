"""Did the numbers in this Python cell come from a query?

``python_exec`` has no warehouse connection. Whatever it calculates with, the model typed. Audit
round ten turned printed numbers into evidence, because a real model had computed something
correctly and the grounding gate refused it. That also made ``print(412000)`` evidence.

The middle ground is to check what goes in. A cell's output supports a claim only if every
number in its code was returned by a query this turn, and at least one was. Small integers and
100 pass, because ``* 100`` and ``[:3]`` are not claims.

This is a check on an honest model that slips, not a proof about a hostile one. Python can build
412,000 out of small integers in ways no static check will catch. What it stops is the plain
case: a remembered or invented number passing through ``print`` on its way to the answer.
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass, field
from typing import Final

from campaign_copilot.grounding import GroundingChecker

__all__ = ["PythonLedger"]

_DIGITS: Final = re.compile(r"\d+(?:\.\d+)?")
_BUILTINS: Final = frozenset(dir(builtins))
#: Percentages are fractions times this.
_UNIT_CONSTANTS: Final = frozenset({"100"})


def _is_trivial(number: str, checker: GroundingChecker) -> bool:
    return number in _UNIT_CONSTANTS or (
        "." not in number and int(number) in checker.ignored_integers
    )


def _bound_names(tree: ast.AST) -> set[str]:
    """Every name the cell defines, however it does so."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


@dataclass
class PythonLedger:
    """Tracks, for one turn, which Python variables were built from query results."""

    checker: GroundingChecker = field(default_factory=GroundingChecker)
    trusted: set[str] = field(default_factory=set)

    def admit(self, code: str, facts: list[float]) -> list[str]:
        """Return the reasons this cell's output licenses nothing. Empty means it does.

        ``facts`` are the numbers earlier tool results licensed this turn. Variables left over
        from an earlier turn are not trusted, for the same reason that an earlier turn's query
        results are not: the rule is that each answer traces to a query run for it.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return ["code that does not parse"]

        literals: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
                if isinstance(node.value, (int, float)):
                    literals.append(
                        format(node.value, "f").rstrip("0").rstrip(".")
                        if isinstance(node.value, float)
                        else str(node.value)
                    )
                elif isinstance(node.value, (str, bytes)):
                    # `int("412000")` is a number wearing quotes.
                    literals.extend(_DIGITS.findall(str(node.value)))

        claimed = [n for n in literals if not _is_trivial(n, self.checker)]
        problems = [n for n in claimed if not self.checker.supports(n, facts)]

        bound = _bound_names(tree)
        loaded = {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        problems += sorted(loaded - bound - self.trusted - _BUILTINS)

        if not problems and not claimed and not loaded & self.trusted:
            problems = ["no number that a query returned"]

        if problems:
            self.trusted -= bound
        else:
            self.trusted |= bound
        return problems
