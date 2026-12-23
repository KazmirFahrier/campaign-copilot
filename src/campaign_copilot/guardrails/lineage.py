"""Where each number in a result set came from.

The grounding gate asks "did a query return this number?". That is only worth asking if the
query *read* the number from the warehouse. A model that wants to state 412,000 has many ways
to make DuckDB hand it back: ``cast('412000' as integer)``, the distance between two date
literals, ``length('...')``, ``count(*)`` over a ``LIMIT 4120``. Refusing each spelling as it
is discovered is a denylist, and rounds nine and ten of ``docs/AUDIT.md`` show how that goes.

So this module traces instead. Two questions are answered on the parsed tree, both resolved
through subqueries, CTEs and set operations:

* **Origin.** Is this output column built only from warehouse columns? If a literal, a constant
  or a row position reaches it, the column may still be shown, but it licenses no number.
* **Measure.** Which registered aggregates does this expression combine? ``sum(revenue_usd)``
  and ``sum(impressions)`` are both registered. Their quotient is not a metric anybody defined.

What it cannot see is meaning. A filter can be tuned until a count returns a chosen value, and
a real number can still be attached to the wrong channel. ``docs/threat-model.md`` says so.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

__all__ = ["Lineage", "UnregisteredCombinationError", "measure_token"]

DIALECT: Final = "duckdb"

#: ``date_part('month', d)`` names a unit in its first argument. That string is a keyword that
#: happens to be quoted, not a value.
_UNIT_FUNCTIONS: Final = frozenset({"date_part", "datepart", "date_trunc", "datetrunc"})


class UnregisteredCombinationError(ValueError):
    """Two registered aggregates were combined into something the registry does not define."""

    def __init__(self, expression: str) -> None:
        """Keep the offending expression for the message returned to the model."""
        super().__init__(expression)
        self.expression = expression


@dataclass(frozen=True, slots=True)
class _Origin:
    """What reaches a value: warehouse columns, something else, both, or neither."""

    warehouse: bool = False
    foreign: bool = False

    def __or__(self, other: _Origin) -> _Origin:
        return _Origin(self.warehouse or other.warehouse, self.foreign or other.foreign)


_NOTHING = _Origin()
_WAREHOUSE = _Origin(warehouse=True)
_FOREIGN = _Origin(foreign=True)


def measure_token(node: exp.Expr) -> str:
    """The canonical spelling of an aggregate, as the registry's allowlist writes it."""
    return node.sql(dialect=DIALECT).lower()


def _is_zero(node: object) -> bool:
    return isinstance(node, exp.Literal) and node.is_number and node.this == "0"


def _value_children(node: exp.Expr) -> Iterator[exp.Expr]:
    """The operands whose *values* can reach the result of ``node``.

    A ``CASE`` condition, a ``FILTER`` clause and a window's ordering choose between values.
    They do not become one, so a literal inside them is an ordinary predicate.
    """
    if isinstance(node, (exp.Cast, exp.Filter, exp.Window)):
        yield node.this
    elif isinstance(node, exp.Nullif):
        yield node.this
        if not _is_zero(node.expression):
            yield node.expression
    elif isinstance(node, exp.Case):
        for branch in node.args.get("ifs") or []:
            yield branch.args["true"]
        if default := node.args.get("default"):
            yield default
    elif isinstance(node, exp.If):
        yield node.args["true"]
        if default := node.args.get("false"):
            yield default
    elif isinstance(node, exp.Anonymous) and str(node.this).lower() in _UNIT_FUNCTIONS:
        yield from node.expressions[1:]
    else:
        yield from node.iter_expressions()


class Lineage:
    """Traces the outputs of one parsed, single-statement query."""

    def __init__(self, tree: exp.Expr) -> None:
        """Index every scope. Raises ``sqlglot.errors.SqlglotError`` on unresolvable names."""
        self._root = tree.unnest() if isinstance(tree, exp.Subquery) else tree
        self._scopes: dict[int, Scope] = {id(s.expression): s for s in traverse_scope(tree)}

    # ------------------------------------------------------------------ outputs

    @property
    def width(self) -> int:
        """How many columns the query was written to return."""
        return len(self._projections(self._root))

    def unlicensed_outputs(self) -> frozenset[int]:
        """Positions of output columns that are not built only from warehouse columns."""
        unlicensed: set[int] = set()
        for select in self._branches(self._root):
            for index, projection in enumerate(select.expressions):
                origin = self._origin(projection, self._scopes.get(id(select)), frozenset())
                if origin.foreign or not origin.warehouse:
                    unlicensed.add(index)
        # `UNION BY NAME` matches columns by name, so positions no longer line up. Be blunt.
        if unlicensed and any(
            s.args.get("by_name") for s in self._root.find_all(exp.SetOperation)
        ):
            return frozenset(range(self.width))
        return frozenset(unlicensed)

    def _branches(self, node: exp.Expr) -> Iterator[exp.Select]:
        """Every SELECT whose rows can appear in ``node``'s result."""
        if isinstance(node, exp.Subquery):
            yield from self._branches(node.this)
        elif isinstance(node, exp.SetOperation):
            yield from self._branches(node.this)
            yield from self._branches(node.expression)
        elif isinstance(node, exp.Select):
            yield node

    def _projections(self, node: exp.Expr) -> list[exp.Expr]:
        first = next(self._branches(node), None)
        return list(first.expressions) if first is not None else []

    # ------------------------------------------------------------------ origins

    def _origin(self, node: exp.Expr, scope: Scope | None, seen: frozenset[int]) -> _Origin:
        if isinstance(node, (exp.Literal, exp.Boolean)):
            return _FOREIGN
        if isinstance(node, exp.Star):
            return _WAREHOUSE
        if isinstance(node, exp.Column):
            found = _NOTHING
            for expression, inner in self._resolve(node, scope, seen):
                found |= (
                    _WAREHOUSE
                    if expression is None
                    else self._origin(expression, inner, seen | {id(expression)})
                )
            return found if found != _NOTHING else _FOREIGN
        if isinstance(node, (exp.Subquery, exp.Select, exp.SetOperation)):
            found = _NOTHING
            for select in self._branches(node):
                inner = self._scopes.get(id(select))
                for projection in select.expressions[:1]:
                    found |= self._origin(projection, inner, seen)
            return found if found != _NOTHING else _FOREIGN
        if isinstance(node, exp.Count) and self._is_row_limited(scope):
            return _FOREIGN  # counting the rows of a LIMIT returns the LIMIT

        found = _NOTHING
        for child in _value_children(node):
            found |= self._origin(child, scope, seen)
        # row_number(), now(), random(), pi(): a value that read nothing.
        if found == _NOTHING and isinstance(node, exp.Func):
            return _FOREIGN
        return found

    def _is_row_limited(self, scope: Scope | None, depth: int = 0) -> bool:
        if scope is None or depth > 20 or scope.expression.args.get("sample"):
            return True
        for source in scope.sources.values():
            if not isinstance(source, Scope):
                if source.args.get("sample") or isinstance(source.parent, exp.TableSample):
                    return True
                continue
            query = source.expression
            if any(query.args.get(key) for key in ("limit", "offset", "sample")):
                return True
            if self._is_row_limited(source, depth + 1):
                return True
            if isinstance(query, exp.SetOperation) and self._is_union_limited(query, depth):
                return True
        return False

    def _is_union_limited(self, query: exp.SetOperation, depth: int) -> bool:
        if query.find(exp.Limit, exp.Offset, exp.Fetch, exp.TableSample):
            return True
        return any(
            self._is_row_limited(self._scopes.get(id(select)), depth + 1)
            for select in self._branches(query)
        )

    def _resolve(
        self, column: exp.Column, scope: Scope | None, seen: frozenset[int]
    ) -> list[tuple[exp.Expr | None, Scope | None]]:
        """Every expression ``column`` may name. ``None`` stands for a real table column.

        An unresolvable name yields nothing, which callers treat as "not from the warehouse".
        """
        name = column.name.lower()
        while scope is not None:
            qualifier = column.table
            sources = (
                [scope.sources[qualifier]]
                if qualifier and qualifier in scope.sources
                else ([] if qualifier else list(scope.sources.values()))
            )
            derived: list[tuple[exp.Expr | None, Scope | None]] = []
            has_table = False
            for source in sources:
                if isinstance(source, Scope):
                    derived.extend(self._named_outputs(source, name))
                else:
                    has_table = True
            if derived:
                # A name that is being resolved through itself is a recursive CTE.
                return [(e, s) for e, s in derived if e is None or id(e) not in seen]
            if has_table:
                # DuckDB lets a projection reuse an alias from the same SELECT list. Without
                # the table's schema the two readings cannot be told apart, so count both.
                found: list[tuple[exp.Expr | None, Scope | None]] = [(None, None)]
                if not qualifier and isinstance(scope.expression, exp.Select):
                    found.extend(
                        (p.this, scope)
                        for p in scope.expression.expressions
                        if isinstance(p, exp.Alias)
                        and p.alias.lower() == name
                        and column not in p.find_all(exp.Column)
                        and id(p.this) not in seen
                    )
                return found
            scope = scope.parent
        return []

    def _named_outputs(
        self, source: Scope, name: str
    ) -> list[tuple[exp.Expr | None, Scope | None]]:
        renamed = [c.lower() for c in source.outer_columns]
        found: list[tuple[exp.Expr | None, Scope | None]] = []
        for select in self._branches(source.expression):
            inner = self._scopes.get(id(select))
            names = [p.alias_or_name.lower() for p in select.expressions]
            names[: len(renamed)] = renamed
            if name in names:
                found.append((select.expressions[names.index(name)], inner))
            elif found:
                # A set operation takes its names from the first branch.
                position = min(len(select.expressions) - 1, self._position(source, name))
                found.append((select.expressions[position], inner))
        return found

    def _position(self, source: Scope, name: str) -> int:
        renamed = [c.lower() for c in source.outer_columns]
        names = [p.alias_or_name.lower() for p in self._projections(source.expression)]
        names[: len(renamed)] = renamed
        return names.index(name) if name in names else 0

    # ----------------------------------------------------------------- measures

    def check_combinations(
        self, aggregates: frozenset[str], ratios: frozenset[tuple[str, str]]
    ) -> None:
        """Refuse arithmetic that mixes measures in a way no registered metric does.

        Allowed: a registered ratio such as ``sum(revenue_usd) / sum(spend_usd)``, and one
        measure compared with itself (a share of total, a change between two periods).

        Raises:
            UnregisteredCombinationError: naming the smallest offending expression.
        """
        measures = _Measures(self, aggregates, ratios)
        for scope in list(self._scopes.values()):
            if isinstance(scope.expression, exp.Select):
                for projection in scope.expression.expressions:
                    measures.of(projection, scope, frozenset())


class _Measures:
    """Computes which measures an expression carries, refusing undefined mixtures."""

    def __init__(
        self, lineage: Lineage, aggregates: frozenset[str], ratios: frozenset[tuple[str, str]]
    ) -> None:
        self._lineage = lineage
        self._aggregates = aggregates
        self._ratios = ratios

    def of(self, node: exp.Expr, scope: Scope | None, seen: frozenset[int]) -> frozenset[str]:
        if isinstance(node, exp.Column):
            return self._column(node, scope, seen)
        if isinstance(node, (exp.Subquery, exp.Select, exp.SetOperation)):
            carried: frozenset[str] = frozenset()
            for select in self._lineage._branches(node):
                inner = self._lineage._scopes.get(id(select))
                for projection in select.expressions[:1]:
                    carried |= self.of(projection, inner, seen)
            return carried
        if isinstance(node, exp.AggFunc):
            return self._aggregate(node, scope, seen)

        operands = [m for c in _value_children(node) if (m := self.of(c, scope, seen))]
        if isinstance(node, (exp.Div, exp.IntDiv, exp.Mul)):
            return self._product(node, operands)
        governed = {m for m in operands if any(self._is_governed(t) for t in m)}
        if len(governed) > 1:
            raise UnregisteredCombinationError(node.sql(dialect=DIALECT))
        return frozenset().union(*operands)

    def _product(self, node: exp.Expr, operands: list[frozenset[str]]) -> frozenset[str]:
        if len(operands) < 2:
            return operands[0] if operands else frozenset()
        left, right = operands
        if not isinstance(node, exp.Mul):
            if len(left) == len(right) == 1:
                pair = (next(iter(left)), next(iter(right)))
                if pair in self._ratios:
                    return frozenset({f"{pair[0]} / {pair[1]}"})
            if left == right:
                return frozenset({f"share of {', '.join(sorted(left))}"})
        raise UnregisteredCombinationError(node.sql(dialect=DIALECT))

    def _is_governed(self, token: str) -> bool:
        return not token.startswith("column ")

    def _column(
        self, node: exp.Column, scope: Scope | None, seen: frozenset[int]
    ) -> frozenset[str]:
        carried: frozenset[str] = frozenset()
        for expression, inner in self._lineage._resolve(node, scope, seen):
            if expression is None:
                # One row of the daily mart already is the sum for that campaign and day.
                summed = f"sum({node.name.lower()})"
                known = summed in self._aggregates
                carried |= {summed if known else f"column {node.name.lower()}"}
            else:
                carried |= self.of(expression, inner, seen | {id(expression)})
        return carried

    def _aggregate(
        self, node: exp.AggFunc, scope: Scope | None, seen: frozenset[int]
    ) -> frozenset[str]:
        # `sum(spend_usd)` over a subquery that aliased revenue to `spend_usd` is revenue.
        inherited: frozenset[str] = frozenset()
        for column in node.find_all(exp.Column):
            for expression, inner in self._lineage._resolve(column, scope, seen):
                if expression is not None:
                    inherited |= self.of(expression, inner, seen | {id(expression)})
        governed = frozenset(t for t in inherited if self._is_governed(t))
        return governed or frozenset({measure_token(node)})
