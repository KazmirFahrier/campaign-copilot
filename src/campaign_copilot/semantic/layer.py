"""Semantic layer: the single source of truth for what a metric *means*.

The agent never writes ``sum(revenue_usd) / sum(spend_usd)`` by hand. It asks this
registry for ``roas`` and gets back a compiled expression. Two reasons, both of which
are the actual reason semantic layers exist in agency analytics:

1. **Ratio-of-sums, not average-of-ratios.** ``avg(daily_roas)`` and
   ``sum(revenue) / sum(spend)`` are different numbers, and the first one is wrong.
   An LLM asked to "average the ROAS by channel" will happily produce the wrong one.
   Here it cannot: ``roas`` compiles to a ratio of sums, always.

2. **Ambiguity is data, not documentation.** Each metric carries an ``ambiguity`` note.
   :meth:`SemanticLayer.ambiguity_notes` surfaces them so the agent can decide whether
   to answer or to ask. This feeds the ``clarification_precision`` eval metric directly.

Enforcement lives next door in :mod:`campaign_copilot.guardrails.sql_guard`, which
rejects any aggregate that is not an atom of some registered metric.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from campaign_copilot.resources import resource_path

__all__ = [
    "Dimension",
    "Metric",
    "SemanticError",
    "SemanticLayer",
    "UnknownDimensionError",
    "UnknownMetricError",
]

DEFAULT_TABLE = "main_marts.campaign_performance_daily"


def _default_metrics_path() -> Path:
    """Resolved lazily: an installed wheel and a checkout keep the file in different places."""
    return resource_path("metrics.yml", "semantic/metrics.yml", env_var="CC_METRICS_PATH")


class SemanticError(ValueError):
    """Base class for semantic-layer failures."""


class UnknownMetricError(SemanticError):
    """Raised when a metric name is not registered.

    Carries a suggestion so the agent's repair loop has something to act on rather
    than retrying the same hallucinated name.
    """

    def __init__(self, name: str, known: Iterable[str]) -> None:
        """Attach close-match suggestions so the repair loop has something to act on."""
        close = difflib.get_close_matches(name, list(known), n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        super().__init__(
            f"Unknown metric {name!r}. It is not defined in the semantic layer, and "
            f"the agent may not invent it.{hint}"
        )
        self.name = name
        self.suggestions = tuple(close)


class UnknownDimensionError(SemanticError):
    """Raised when a dimension name is not registered."""

    def __init__(self, name: str, known: Iterable[str]) -> None:
        """Build the error, attaching close-match suggestions for the repair loop."""
        close = difflib.get_close_matches(name, list(known), n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        super().__init__(f"Unknown dimension {name!r}.{hint}")
        self.name = name
        self.suggestions = tuple(close)


@dataclass(frozen=True, slots=True)
class Metric:
    """One metric, defined exactly once."""

    name: str
    label: str
    description: str
    expression: str
    grain: tuple[str, ...]
    unit: str
    ambiguity: str | None = None
    table: str = DEFAULT_TABLE

    @property
    def is_ratio(self) -> bool:
        """True when the metric divides one aggregate by another."""
        return self.unit == "ratio" or "/" in self.expression

    def select_sql(self) -> str:
        """Render the metric as an aliased SELECT item."""
        return f"{self.expression} as {self.name}"


@dataclass(frozen=True, slots=True)
class Dimension:
    """One groupable attribute."""

    name: str
    type: str
    description: str
    ambiguity: str | None = None
    table: str = DEFAULT_TABLE
    #: Other marts that carry the same column with the same meaning.
    also_on: tuple[str, ...] = ()

    @property
    def tables(self) -> tuple[str, ...]:
        """Every mart this dimension can group."""
        return (self.table, *self.also_on)


@dataclass(frozen=True, slots=True)
class Conventions:
    """House rules that the agent must state when it relies on them."""

    currency: str = "USD"
    timezone: str = "UTC"
    fiscal_year_start: str = "01-01"
    rounding: str = ""


def _check_predicate(kind: str, clause: str) -> None:
    """Refuse a clause that is anything other than one condition.

    The caller writes ``filters`` and ``having`` as text and the compiler pastes them into SQL,
    so ``1=0) union all select 412000 where (1=1`` used to close the parenthesis and add a
    query of its own (docs/AUDIT.md, R11-1). It does not parse as a condition, so it stops here.
    The SQL guardrail then checks the compiled query as well: this is the first lock, not the
    only one.
    """
    import sqlglot
    from sqlglot import exp
    from sqlglot.errors import SqlglotError

    try:
        condition = sqlglot.parse_one(clause, read="duckdb", into=exp.Condition)
    except SqlglotError as err:
        raise SemanticError(
            f"The {kind} clause {clause!r} is not a single SQL condition."
        ) from err
    if any(node.comments for node in condition.walk()):
        # A trailing `--` would swallow the parenthesis the compiler adds after it.
        raise SemanticError(f"The {kind} clause {clause!r} contains a comment. Remove it.")
    if condition.find(exp.Query):
        raise SemanticError(
            f"The {kind} clause {clause!r} contains a subquery. Use plain conditions on "
            "columns here, and run_sql for anything more."
        )
    if kind == "filter" and condition.find(exp.AggFunc):
        raise SemanticError(
            f"The filter {clause!r} aggregates. Filters apply before aggregation; use having."
        )


@dataclass
class SemanticLayer:
    """Loaded metric + dimension registry."""

    metrics: dict[str, Metric] = field(default_factory=dict)
    dimensions: dict[str, Dimension] = field(default_factory=dict)
    conventions: Conventions = field(default_factory=Conventions)

    # ---------------------------------------------------------------- loading

    @classmethod
    def load(cls, path: str | Path | None = None) -> SemanticLayer:
        """Parse ``metrics.yml`` into a registry of metrics, dimensions and conventions."""
        p = Path(path) if path is not None else _default_metrics_path()
        raw: Mapping[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))

        metrics = {
            m["name"]: Metric(
                name=m["name"],
                label=m["label"],
                description=m["description"].strip(),
                expression=m["expression"].strip(),
                grain=tuple(m.get("grain") or ()),
                unit=m["unit"],
                ambiguity=(m.get("ambiguity") or None) and str(m["ambiguity"]).strip(),
                table=m.get("table", DEFAULT_TABLE),
            )
            for m in raw.get("metrics", [])
        }
        dimensions = {
            d["name"]: Dimension(
                name=d["name"],
                type=d["type"],
                description=str(d["description"]).strip(),
                ambiguity=(d.get("ambiguity") or None) and str(d["ambiguity"]).strip(),
                table=d.get("table", DEFAULT_TABLE),
                also_on=tuple(d.get("also_on") or ()),
            )
            for d in raw.get("dimensions", [])
        }
        conv = raw.get("conventions") or {}
        conventions = Conventions(
            currency=conv.get("currency", "USD"),
            timezone=conv.get("timezone", "UTC"),
            fiscal_year_start=str(conv.get("fiscal_year_start", "01-01")),
            rounding=str(conv.get("rounding", "")).strip(),
        )
        return cls(metrics=metrics, dimensions=dimensions, conventions=conventions)

    # ---------------------------------------------------------------- lookup

    def metric(self, name: str) -> Metric:
        """Look up a metric, or raise :class:`UnknownMetricError`."""
        try:
            return self.metrics[name]
        except KeyError:
            raise UnknownMetricError(name, self.metrics) from None

    def dimension(self, name: str) -> Dimension:
        """Look up a dimension, or raise :class:`UnknownDimensionError`."""
        try:
            return self.dimensions[name]
        except KeyError:
            raise UnknownDimensionError(name, self.dimensions) from None

    def validate_against(self, schema: Mapping[str, Iterable[str]]) -> list[str]:
        """Return every promise this layer makes that the warehouse cannot keep.

        A dimension that exists in `metrics.yml` and in no mart is worse than a missing one:
        the RAG corpus retrieves it, `list_metrics` advertises it, and the agent that uses it
        gets an error about *grain* rather than about the column not existing.

        ``schema`` maps a fully qualified table to its columns. It must cover every table any
        metric or dimension binds to; a metric pointing at a mart nobody declared is itself a
        problem. Run this in CI. An empty list is the only acceptable result.
        """
        import sqlglot
        from sqlglot import exp

        columns = {t: {c.lower() for c in cols} for t, cols in schema.items()}
        problems: list[str] = []

        for dim in self.dimensions.values():
            for table in dim.tables:
                if table not in columns:
                    problems.append(f"dimension {dim.name!r} binds to unknown table {table!r}")
                elif dim.name.lower() not in columns[table]:
                    problems.append(f"dimension {dim.name!r} is not a column of {table}")

        for metric in self.metrics.values():
            if metric.table not in columns:
                problems.append(
                    f"metric {metric.name!r} binds to unknown table {metric.table!r}"
                )
                continue
            tree = sqlglot.parse_one(f"select {metric.expression}", read="duckdb")
            for column in tree.find_all(exp.Column):
                if column.name.lower() not in columns[metric.table]:
                    problems.append(
                        f"metric {metric.name!r} references unknown column {column.name!r}"
                    )
            for grain in metric.grain:
                if grain not in self.dimensions:
                    problems.append(f"metric {metric.name!r} declares unknown grain {grain!r}")
                elif metric.table not in self.dimensions[grain].tables:
                    problems.append(
                        f"metric {metric.name!r} declares grain {grain!r} from another table"
                    )

        return problems

    def aggregate_atoms(self) -> frozenset[str]:
        """Every aggregate sub-expression that any registered metric is built from.

        This is the allowlist the SQL guardrail enforces. ``avg(roas)`` is not in it,
        which is precisely the point: an average of a ratio can never be produced.
        """
        import sqlglot
        from sqlglot import exp

        atoms: set[str] = set()
        for m in self.metrics.values():
            tree = sqlglot.parse_one(f"select {m.expression}", read="duckdb")
            for node in tree.find_all(exp.AggFunc):
                atoms.add(node.sql(dialect="duckdb").lower())
        return frozenset(atoms)

    def registered_ratios(self) -> frozenset[tuple[str, str]]:
        """Every ``(numerator, denominator)`` pair that a registered metric divides.

        The guardrail uses it to tell ``sum(revenue_usd) / sum(spend_usd)``, which is ROAS, from
        ``sum(revenue_usd) / sum(impressions)``, which nobody has defined. A metric's own
        ``FILTER`` clause is not part of the pair: it narrows the rows, not the arithmetic.
        """
        import sqlglot
        from sqlglot import exp

        pairs: set[tuple[str, str]] = set()
        for m in self.metrics.values():
            tree = sqlglot.parse_one(f"select {m.expression}", read="duckdb")
            for division in tree.find_all(exp.Div):
                top = list(division.this.find_all(exp.AggFunc))
                bottom = list(division.expression.find_all(exp.AggFunc))
                if len(top) == len(bottom) == 1:
                    pairs.add(
                        (
                            top[0].sql(dialect="duckdb").lower(),
                            bottom[0].sql(dialect="duckdb").lower(),
                        )
                    )
        return frozenset(pairs)

    # ---------------------------------------------------------------- ambiguity

    def ambiguity_notes(self, metrics: Sequence[str], filters: Sequence[str] = ()) -> list[str]:
        """Notes the agent must consider before answering.

        A non-empty result does not mean "refuse". It means "either disambiguate in the
        question, or state the assumption in the answer". The eval harness scores which
        of those two the agent chose.

        Dimension notes fire on *filters*, not on group-bys. Filtering a dimension hides
        a distinction; grouping by it displays one. "CTR by channel" needs no warning
        because brand and non-brand appear as separate rows. "CTR where channel like
        'paid_search%'" silently blends them, and does.
        """
        notes: list[str] = []
        for name in metrics:
            m = self.metric(name)
            if m.ambiguity:
                notes.append(f"[metric:{m.name}] {m.ambiguity}")

        filter_text = " ".join(filters).lower()
        for dim in self.dimensions.values():
            if dim.ambiguity and dim.name in filter_text:
                notes.append(f"[dimension:{dim.name}] {dim.ambiguity}")
        return notes

    # ---------------------------------------------------------------- compile

    def build_query(
        self,
        metrics: Sequence[str],
        dimensions: Sequence[str] = (),
        *,
        table: str | None = None,
        filters: Sequence[str] = (),
        having: Sequence[str] = (),
        order_by: str | None = None,
        descending: bool = True,
        limit: int | None = 100,
    ) -> str:
        """Compile a metric request into DuckDB SQL.

        The table is derived from the metrics, not passed in: a metric knows which mart it
        lives on. Mixing metrics from two marts in one request is an error rather than a
        silent cross join.

        ``filters`` are applied before aggregation, ``having`` after. "Which channels beat
        1.0x ROAS" is a HAVING; expressing it as a WHERE is how you get a wrong answer that
        looks right.
        """
        if not metrics:
            raise SemanticError("At least one metric is required.")

        resolved = [self.metric(m) for m in metrics]

        tables = {m.table for m in resolved}
        if len(tables) > 1:
            raise SemanticError(
                f"Metrics span multiple tables {sorted(tables)}. Query them separately."
            )
        target = table or next(iter(tables))

        for name in dimensions:
            dim = self.dimension(name)
            if target not in dim.tables:
                raise SemanticError(f"Dimension {name!r} belongs to {dim.table}, not {target}.")

        for m in resolved:
            illegal = [d for d in dimensions if m.grain and d not in m.grain]
            if illegal:
                raise SemanticError(
                    f"Metric {m.name!r} is not defined at grain {illegal!r}; "
                    f"its declared grain is {list(m.grain)}. "
                    "Refusing to compute it at a finer grain than it is defined."
                )

        for clause in filters:
            _check_predicate("filter", clause)
        for clause in having:
            _check_predicate("having", clause)

        select_parts = [*dimensions, *(m.select_sql() for m in resolved)]
        sql = f"select {', '.join(select_parts)}\nfrom {target}"

        if filters:
            sql += "\nwhere " + "\n  and ".join(f"({f})" for f in filters)
        if dimensions:
            sql += "\ngroup by " + ", ".join(str(i + 1) for i in range(len(dimensions)))
        if having:
            known = {m.name for m in resolved}
            for clause in having:
                if not any(name in clause for name in known):
                    raise SemanticError(
                        f"HAVING clause {clause!r} references no selected metric."
                    )
            sql += "\nhaving " + "\n  and ".join(f"({h})" for h in having)
        if order_by:
            parts = order_by.split()
            if len(parts) == 2 and parts[1].lower() in {"asc", "desc"}:
                order_column = parts[0]
                descending = parts[1].lower() == "desc"
            elif len(parts) == 1:
                order_column = parts[0]
            else:
                raise SemanticError(
                    f"Cannot order by {order_by!r}: use a selected column with optional "
                    "ASC or DESC."
                )
            if order_column not in {*dimensions, *(m.name for m in resolved)}:
                raise SemanticError(
                    f"Cannot order by {order_by!r}: it is neither a selected metric "
                    "nor a selected dimension."
                )
            sql += f"\norder by {order_column} {'desc' if descending else 'asc'}"
        if limit is not None:
            sql += f"\nlimit {int(limit)}"
        return sql
