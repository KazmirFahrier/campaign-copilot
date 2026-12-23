"""Where each number in a result set came from.

The grounding gate asks "did a query return this number?". That is only worth asking if the
query *read* the number from the warehouse. A model that wants to state 412,000 has many ways
to make DuckDB hand it back: ``cast('412000' as integer)``, ``count(*)`` over a
``LIMIT 412000``, ``s + s``, a recursive CTE that counts. Refusing each spelling as it is
discovered is a denylist, and ``docs/AUDIT.md`` shows three rounds of how that goes.

So this module lists what *is* evidence, and everything else is not. Two questions are answered
on the parsed tree, both resolved through subqueries, CTEs and set operations:

* **Origin.** An output column supports a claim if it is one of these, and nothing else:

  - a value stored in a mart, or the year, month or day of a stored date;
  - a ``sum`` or ``count`` over every row the query's filters select from one mart;
  - a quotient of two of those, or the difference or percentage change between two values of the
    same measure.

  There is no addition, because a query that can add can count to any number. For the same
  reason a total must read whole rows: a ``LIMIT``, a join, a ``UNION`` or a row position lets
  the query decide how often a row is counted. "The top three" is the exception: a ``LIMIT`` of
  twelve or less can only count to numbers the grounding gate ignores anyway.
* **Measure.** Which registered aggregates does this expression combine? ``sum(revenue_usd)``
  and ``sum(impressions)`` are both registered. Their quotient is not a metric anybody defined.

What it cannot see is meaning. A filter can be tuned until a count returns a chosen value, and
a real number can still be attached to the wrong channel. ``docs/threat-model.md`` says so.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final

from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

__all__ = ["Lineage", "UnregisteredCombinationError", "measure_token"]

DIALECT: Final = "duckdb"

#: Calls that return part of a date. The unit is a keyword, even where DuckDB has it quoted.
_DATE_PARTS: Final = (
    exp.Year,
    exp.Quarter,
    exp.Month,
    exp.Week,
    exp.WeekOfYear,
    exp.Day,
    exp.DayOfMonth,
    exp.DayOfWeek,
    exp.DayOfWeekIso,
    exp.DayOfYear,
    exp.DateTrunc,
    exp.TimestampTrunc,
    exp.LastDay,
)
_UNIT_FUNCTIONS: Final = frozenset({"date_part", "datepart", "date_trunc", "datetrunc"})
_UNITS: Final = frozenset(
    {"year", "quarter", "month", "week", "weekofyear", "day", "dayofmonth"}
    | {"dow", "isodow", "weekday", "dayofweek", "doy", "dayofyear"}
)

#: Calls that return their first argument, give or take its precision or its sign.
_SAME_VALUE: Final = (
    exp.Alias,
    exp.Paren,
    exp.Nullif,
    exp.Round,
    exp.Trunc,
    exp.Ceil,
    exp.Floor,
    exp.Abs,
    exp.Filter,
)
#: Functions a subquery may project or group by and still return one row per row. ``unnest``
#: repeats rows, and so do DuckDB macros over it, so an unknown function counts as repeating.
_ONE_ROW_EACH: Final = (
    exp.AggFunc,
    exp.Case,
    exp.Cast,
    exp.Coalesce,
    exp.Concat,
    exp.Connector,
    exp.Date,
    exp.Dayname,
    exp.Extract,
    exp.If,
    exp.Lower,
    exp.Monthname,
    exp.RowNumber,
    exp.Substring,
    exp.TimeToStr,
    exp.Trim,
    exp.Upper,
    *_DATE_PARTS,
    *_SAME_VALUE,
)
_SUBTOTALS: Final = (exp.Rollup, exp.Cube, exp.GroupingSets)
#: The largest whole number that is not a claim (``GroundingChecker.ignored_integers``).
_SMALL_LIMIT: Final = 12
#: ``true::int`` is 1, and sums of 1 are counts. So a cast must keep the value a value.
_VALUE_TYPES: Final = (
    exp.DataType.NUMERIC_TYPES | exp.DataType.TEXT_TYPES | exp.DataType.TEMPORAL_TYPES
) - {exp.DataType.Type.BIT}


class UnregisteredCombinationError(ValueError):
    """Two registered aggregates were combined into something the registry does not define."""

    def __init__(self, expression: str) -> None:
        """Keep the offending expression for the message returned to the model."""
        super().__init__(expression)
        self.expression = expression


class _Kind(Enum):
    """What a value is, which decides what may still be calculated from it."""

    OTHER = auto()  #: not evidence, and nothing built from it is
    QUANTITY = auto()  #: a stored value or a total: may be summed, divided, compared
    QUOTIENT = auto()  #: a ratio or a distinct count: may be divided or compared, never summed
    CHANGE = auto()  #: a difference of two like values: may be divided by one of them
    FINAL = auto()  #: evidence as it stands: nothing further may be calculated from it


@dataclass(frozen=True, slots=True)
class _Value:
    """A kind, and the warehouse measures it was read from."""

    kind: _Kind
    reads: frozenset[str] = frozenset()


_OTHER = _Value(_Kind.OTHER)
_COMPARABLE: Final = frozenset({_Kind.QUANTITY, _Kind.QUOTIENT})


def measure_token(node: exp.Expr) -> str:
    """The canonical spelling of an aggregate, as the registry's allowlist writes it."""
    return node.sql(dialect=DIALECT).lower()


def _either(values: list[_Value]) -> _Value:
    """A value that may be any of ``values``, such as the branches of a ``CASE``."""
    if not values or any(v.kind is _Kind.OTHER for v in values):
        return _OTHER
    if all(v == values[0] for v in values):
        return values[0]
    return _Value(_Kind.FINAL, frozenset().union(*(v.reads for v in values)))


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


def _own_nodes(select: exp.Select) -> Iterator[exp.Expr]:
    """Every node of ``select`` that does not belong to a query nested inside it."""
    for child in select.iter_expressions():
        yield from child.walk(prune=lambda n: isinstance(n, (exp.Select, exp.SetOperation)))


class Lineage:
    """Traces the outputs of one parsed, single-statement query."""

    def __init__(self, tree: exp.Expr) -> None:
        """Index every scope. Raises ``sqlglot.errors.SqlglotError`` on unresolvable names."""
        self._root = tree.unnest() if isinstance(tree, exp.Subquery) else tree
        self._scopes: dict[int, Scope] = {id(s.expression): s for s in traverse_scope(tree)}
        #: ``s + s`` nested forty deep names a trillion leaves. Each is traced once.
        self._values: dict[int, _Value] = {}
        self._whole: dict[int, bool] = {}
        self._positions: dict[int, bool] = {}

    # ------------------------------------------------------------------ outputs

    @property
    def width(self) -> int:
        """How many columns the query was written to return."""
        return len(self._projections(self._root))

    def unlicensed_outputs(self) -> frozenset[int]:
        """Positions of output columns that are not evidence."""
        if self._root.find(exp.Pivot):  # turns names into values, or values into names
            return frozenset(range(self.width))
        unlicensed: set[int] = set()
        for select in self._branches(self._root):
            for index, projection in enumerate(select.expressions):
                value = self._value(projection, self._scopes.get(id(select)))
                if value.kind is _Kind.OTHER:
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

    # ------------------------------------------------------------------- origin

    def _value(self, node: exp.Expr, scope: Scope | None) -> _Value:
        """Classify ``node``. A name defined through itself reads nothing, so it is OTHER."""
        if id(node) not in self._values:
            self._values[id(node)] = _OTHER
            self._values[id(node)] = self._classify(node, scope)
        return self._values[id(node)]

    def _classify(self, node: exp.Expr, scope: Scope | None) -> _Value:
        if isinstance(node, exp.Column):
            return _either([self._read(node, e, s) for e, s in self._resolve(node, scope)])
        if isinstance(node, (exp.Subquery, exp.Select, exp.SetOperation)):
            return _either(
                [
                    self._value(select.expressions[0], self._scopes.get(id(select)))
                    for select in self._branches(node)
                ]
            )
        if isinstance(node, _SAME_VALUE):
            return self._value(node.this, scope)
        if isinstance(node, exp.Cast):
            return self._value(node.this, scope) if node.to.this in _VALUE_TYPES else _OTHER
        if isinstance(node, (exp.Case, exp.If, exp.Coalesce)):
            branches = [c for c in _value_children(node) if not isinstance(c, exp.Null)]
            return _either([self._value(c, scope) for c in branches])
        if isinstance(node, exp.Window):
            # Ordered, a window numbers the rows: `count(*) over (order by x)` is 1, 2, 3...
            ordered = any(node.args.get(key) for key in ("order", "spec", "alias"))
            return _OTHER if ordered else self._value(node.this, scope)
        if isinstance(node, exp.AggFunc):
            return self._total(node, scope)
        if isinstance(node, (exp.Div, exp.IntDiv, exp.Sub)):
            combine = self._difference if isinstance(node, exp.Sub) else self._quotient
            return combine(self._value(node.this, scope), self._value(node.expression, scope))
        return self._date_part(node, scope)

    def _read(self, column: exp.Column, source: exp.Expr | None, scope: Scope | None) -> _Value:
        if source is not None:
            return self._value(source, scope)
        name = column.name.lower()
        # `rowid` is a position. `where rowid < 412` is a LIMIT by another name.
        return _OTHER if name == "rowid" else _Value(_Kind.QUANTITY, frozenset({name}))

    def _total(self, node: exp.AggFunc, scope: Scope | None) -> _Value:
        if scope is None or not self._reads_whole_rows(scope):
            return _OTHER
        if isinstance(node, exp.Count):
            distinct = isinstance(node.this, exp.Distinct)
            # A person who bought on two days is one customer, so distinct counts do not add up.
            kind = _Kind.QUOTIENT if distinct else _Kind.QUANTITY
            return _Value(kind, frozenset({measure_token(node)}))
        value = self._value(node.this, scope)
        if isinstance(node, exp.Sum):
            return value if value.kind is _Kind.QUANTITY and len(value.reads) == 1 else _OTHER
        # Whether an average is a metric is the registry's decision, made before this one.
        if isinstance(node, (exp.Avg, exp.Min, exp.Max, exp.Median)):
            return _Value(_Kind.QUOTIENT, value.reads) if value.kind in _COMPARABLE else _OTHER
        return _OTHER

    @staticmethod
    def _difference(left: _Value, right: _Value) -> _Value:
        # One subtraction, never two: `a - (b - c)` is an addition.
        if left.kind in _COMPARABLE and left == right:
            return _Value(_Kind.CHANGE, left.reads)
        return _OTHER

    @staticmethod
    def _quotient(left: _Value, right: _Value) -> _Value:
        if right.kind not in _COMPARABLE:
            return _OTHER
        if left.kind in _COMPARABLE:
            return _Value(_Kind.QUOTIENT, left.reads | right.reads)
        if left.kind is _Kind.CHANGE and left.reads == right.reads:
            return _Value(_Kind.FINAL, left.reads)
        return _OTHER

    def _date_part(self, node: exp.Expr, scope: Scope | None) -> _Value:
        date: exp.Expr | None = None
        if isinstance(node, _DATE_PARTS):
            date = node.this
        elif isinstance(node, exp.Extract) and node.name.lower() in _UNITS:
            date = node.expression
        elif (
            isinstance(node, exp.Anonymous)
            and str(node.this).lower() in _UNIT_FUNCTIONS
            and len(node.expressions) == 2
            and node.expressions[0].name.lower() in _UNITS
        ):
            date = node.expressions[1]
        if date is None:
            return _OTHER
        value = self._value(date, scope)
        return value if value.kind is _Kind.OTHER else _Value(_Kind.FINAL, value.reads)

    # --------------------------------------------------------------- whole rows

    def _reads_whole_rows(self, scope: Scope) -> bool:
        """Does an aggregate in ``scope`` read each row its filters select exactly once?"""
        key = id(scope.expression)
        if key not in self._whole:
            self._whole[key] = False
            self._whole[key] = self._is_plain(scope) and all(
                self._passes_whole_rows(source)
                for source in self._inputs(scope)
                if isinstance(source, Scope)
            )
        return self._whole[key]

    def _is_plain(self, scope: Scope) -> bool:
        """One source, unsampled, and no filter on where a row stands."""
        select = scope.expression
        if not isinstance(select, exp.Select) or len(scope.selected_sources) != 1:
            return False
        for node in _own_nodes(select):
            if isinstance(node, (exp.Join, exp.Lateral, exp.TableSample, exp.Pivot)):
                return False
            if isinstance(node, (exp.Where, exp.Having, exp.Filter, exp.Case, exp.If)) and any(
                self._is_position(column, scope) for column in node.find_all(exp.Column)
            ):
                return False
        return True

    def _is_position(self, column: exp.Column, scope: Scope | None) -> bool:
        """`where rowid < 412` and `where rn <= 412` are a LIMIT by another name."""
        if id(column) not in self._positions:
            self._positions[id(column)] = False
            self._positions[id(column)] = any(
                column.name.lower() == "rowid"
                if source is None
                else source.find(exp.Window) is not None
                or any(self._is_position(c, inner) for c in source.find_all(exp.Column))
                for source, inner in self._resolve(column, scope)
            )
        return self._positions[id(column)]

    @staticmethod
    def _inputs(scope: Scope) -> Iterator[object]:
        """What decides which rows ``scope`` reads: its table, and any query in its filters."""
        for _, source in scope.selected_sources.values():
            yield source
        yield from scope.subquery_scopes

    @staticmethod
    def _is_one_row_each(expression: exp.Expr) -> bool:
        return all(
            isinstance(n, _ONE_ROW_EACH)
            or (isinstance(n, exp.Anonymous) and str(n.this).lower() in _UNIT_FUNCTIONS)
            for n in expression.find_all(exp.Func)
        )

    @staticmethod
    def _is_small(query: exp.Select) -> bool:
        limit = query.args.get("limit")
        if limit is None:
            return not query.args.get("offset")
        count = limit.expression if isinstance(limit, exp.Limit) else None
        return (
            isinstance(count, exp.Literal)
            and count.is_int
            and int(count.name) <= _SMALL_LIMIT
            and not limit.args.get("limit_options")  # LIMIT 10 PERCENT
        )

    def _passes_whole_rows(self, source: Scope) -> bool:
        """Does a subquery hand on its rows, with none dropped by position and none repeated?"""
        query = source.expression
        if not isinstance(query, exp.Select):
            return False  # a UNION can list the same rows twice
        if query.args.get("qualify") or not self._is_small(query):
            return False
        if any(isinstance(n, _SUBTOTALS) for n in _own_nodes(query)):
            return False  # subtotals listed beside the rows they add up
        shape = [*query.expressions, *filter(None, [query.args.get("group")])]
        if not all(self._is_one_row_each(expression) for expression in shape):
            return False
        return self._reads_whole_rows(source)

    # -------------------------------------------------------------------- names

    def _resolve(
        self, column: exp.Column, scope: Scope | None
    ) -> list[tuple[exp.Expr | None, Scope | None]]:
        """Every expression ``column`` may name. ``None`` stands for a real table column.

        An unresolvable name yields nothing, which callers treat as "not from the warehouse".
        """
        name = column.name.lower()
        while scope is not None:
            # Only what this SELECT reads from. An unused CTE defines none of its names.
            selected = {alias: source for alias, (_, source) in scope.selected_sources.items()}
            qualifier = column.table
            sources = (
                [selected[qualifier]]
                if qualifier and qualifier in selected
                else ([] if qualifier else list(selected.values()))
            )
            derived: list[tuple[exp.Expr | None, Scope | None]] = []
            has_table = False
            for source in sources:
                if isinstance(source, Scope):
                    derived.extend(self._named_outputs(source, name))
                else:
                    has_table = True
            if derived:
                return derived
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
                    measures.of(projection, scope)


class _Measures:
    """Computes which measures an expression carries, refusing undefined mixtures."""

    def __init__(
        self, lineage: Lineage, aggregates: frozenset[str], ratios: frozenset[tuple[str, str]]
    ) -> None:
        self._lineage = lineage
        self._aggregates = aggregates
        self._ratios = ratios
        self._carried: dict[int, frozenset[str]] = {}

    def of(self, node: exp.Expr, scope: Scope | None) -> frozenset[str]:
        if id(node) not in self._carried:
            self._carried[id(node)] = (
                frozenset()
            )  # a name defined through itself carries nothing
            self._carried[id(node)] = self._combine(node, scope)
        return self._carried[id(node)]

    def _combine(self, node: exp.Expr, scope: Scope | None) -> frozenset[str]:
        if isinstance(node, exp.Column):
            return self._column(node, scope)
        if isinstance(node, (exp.Subquery, exp.Select, exp.SetOperation)):
            carried: frozenset[str] = frozenset()
            for select in self._lineage._branches(node):
                inner = self._lineage._scopes.get(id(select))
                for projection in select.expressions[:1]:
                    carried |= self.of(projection, inner)
            return carried
        if isinstance(node, exp.AggFunc):
            return self._aggregate(node, scope)

        operands = [m for c in _value_children(node) if (m := self.of(c, scope))]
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

    def _column(self, node: exp.Column, scope: Scope | None) -> frozenset[str]:
        carried: frozenset[str] = frozenset()
        for expression, inner in self._lineage._resolve(node, scope):
            if expression is None:
                # One row of the daily mart already is the sum for that campaign and day.
                summed = f"sum({node.name.lower()})"
                known = summed in self._aggregates
                carried |= {summed if known else f"column {node.name.lower()}"}
            else:
                carried |= self.of(expression, inner)
        return carried

    def _aggregate(self, node: exp.AggFunc, scope: Scope | None) -> frozenset[str]:
        # `sum(spend_usd)` over a subquery that aliased revenue to `spend_usd` is revenue.
        inherited: frozenset[str] = frozenset()
        for column in node.find_all(exp.Column):
            for expression, inner in self._lineage._resolve(column, scope):
                if expression is not None:
                    inherited |= self.of(expression, inner)
        governed = frozenset(t for t in inherited if self._is_governed(t))
        return governed or frozenset({measure_token(node)})
