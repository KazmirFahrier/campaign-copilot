"""Static SQL validation, performed on the AST, before anything reaches the warehouse.

A string-matching guard ("does the query contain the word DROP?") is defeated by
``/**/``, by ``dRoP``, by a comment, and by a second statement after a semicolon. So we
parse instead. Every rule below operates on the parsed tree.

Rules, in order:

1. The text must parse as exactly one statement.
2. That statement must be a ``SELECT`` (optionally with CTEs, optionally a set
   operation). Anything else -- ``INSERT``, ``DROP``, ``ATTACH``, ``COPY``, ``INSTALL``,
   ``PRAGMA`` -- is rejected. DuckDB's ``ATTACH`` and ``read_csv`` are the interesting
   ones: they are how a prompt-injected agent reaches the filesystem.
3. Every table referenced must be on the allowlist. CTE names are resolved first so a
   CTE cannot masquerade as a table.
4. Table functions that touch the filesystem or network are rejected by name.
5. ``SELECT *`` is rejected by default: it makes result-set diffs in the eval harness
   unstable and it leaks columns the agent was never told about.
6. Every aggregate must be an atom of a registered metric. ``avg(roas)`` is rejected;
   ``sum(revenue_usd)`` is allowed. This is what stops the agent inventing arithmetic.
7. A query must read an allowlisted table, and a projected numeric literal is rejected.
   Otherwise the model can turn its own guess into a "tool fact" with
   ``SELECT 412000 AS spend`` and defeat the grounding gate. For the same reason, rows
   written into the query itself (``VALUES``, ``UNNEST``) are not a source.
8. ``WITH RECURSIVE`` is rejected. It is a loop, and a loop can count to any number.
9. Registered aggregates may be combined only as a registered metric, or with themselves.
   ``sum(revenue_usd) / sum(impressions)`` uses two allowed atoms to invent a third metric.
10. A ``LIMIT`` is injected if absent and clamped if excessive.

Passing the rules makes a query safe to run. It does not make every number in the result
evidence: ``length(channel)`` and ``spend + spend`` are legal SQL.
:attr:`GuardResult.unlicensed` lists the output columns that are neither stored values nor
metrics, so that the caller can show them without letting them support a claim. See
:mod:`campaign_copilot.guardrails.lineage`.

The guard returns rewritten SQL. ``run_sql`` executes *that*, never the original string.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, cast

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from campaign_copilot.guardrails.lineage import Lineage, UnregisteredCombinationError

if TYPE_CHECKING:
    from campaign_copilot.semantic.layer import SemanticLayer

__all__ = [
    "GuardResult",
    "GuardrailViolation",
    "SqlGuard",
    "SqlGuardConfig",
    "ViolationCode",
]

DIALECT: Final = "duckdb"

#: Table functions that read the filesystem, the network, or DuckDB internals.
FORBIDDEN_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_text",
        "read_blob",
        "parquet_scan",
        "csv_scan",
        "glob",
        "sniff_csv",
        "load",
        "install",
        "duckdb_settings",
        "duckdb_extensions",
        "getenv",
        "shell",
        "system",
    }
)


class ViolationCode(str):
    """Machine-readable rejection reasons, returned to the model on failure."""

    PARSE_ERROR = "PARSE_ERROR"
    MULTIPLE_STATEMENTS = "MULTIPLE_STATEMENTS"
    NOT_A_SELECT = "NOT_A_SELECT"
    TABLE_NOT_ALLOWED = "TABLE_NOT_ALLOWED"
    FUNCTION_NOT_ALLOWED = "FUNCTION_NOT_ALLOWED"
    STAR_NOT_ALLOWED = "STAR_NOT_ALLOWED"
    UNREGISTERED_AGGREGATE = "UNREGISTERED_AGGREGATE"
    TABLE_REQUIRED = "TABLE_REQUIRED"
    LITERAL_PROJECTION = "LITERAL_PROJECTION"
    RECURSION_NOT_ALLOWED = "RECURSION_NOT_ALLOWED"
    UNREGISTERED_COMBINATION = "UNREGISTERED_COMBINATION"


class GuardrailViolation(Exception):  # noqa: N818
    """A query was rejected. ``code`` is fed back to the model; ``message`` to the log."""

    def __init__(self, code: str, message: str) -> None:
        """Record the machine-readable ``code`` and the human-readable ``message``."""
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class SqlGuardConfig:
    """Policy for a single guard instance."""

    allowed_tables: frozenset[str] = frozenset(
        {
            "main_marts.campaign_performance_daily",
            "main_marts.channel_attribution",
            "main_marts.customer_ltv",
            "main_marts.spend_and_orders",
        }
    )
    allowed_aggregates: frozenset[str] = frozenset()
    #: ``(numerator, denominator)`` pairs that some registered metric divides. Empty means no
    #: ratio of two different measures is allowed, so forgetting to pass it fails closed.
    #: Use :func:`guard_from_semantic_layer`, which reads both sets from the registry.
    registered_ratios: frozenset[tuple[str, str]] = frozenset()
    default_limit: int = 100
    max_limit: int = 10_000
    allow_star: bool = False
    require_registered_aggregates: bool = True

    @property
    def allowed_bare_tables(self) -> frozenset[str]:
        """Allowlisted table names with their schema stripped."""
        return frozenset(t.split(".")[-1] for t in self.allowed_tables)


@dataclass(slots=True)
class GuardResult:
    """The rewritten, safe-to-execute query plus anything the caller should know."""

    sql: str
    warnings: list[str] = field(default_factory=list)
    #: Positions of output columns whose numbers may be shown and may not support a claim.
    unlicensed: frozenset[int] = frozenset()
    #: How many columns the query was written to return, or ``None`` when a star hides it.
    width: int | None = None


class SqlGuard:
    """Validates and rewrites a candidate query."""

    def __init__(self, config: SqlGuardConfig | None = None) -> None:
        """Build a guard with ``config``, or a conservative default policy."""
        self.config = config or SqlGuardConfig()

    # ------------------------------------------------------------------ public

    def check(self, sql: str) -> GuardResult:
        """Validate ``sql`` and return a rewritten, safe-to-execute query.

        Raises:
            GuardrailViolation: if any rule fails. Inspect ``.code`` to repair. It is the only
                exception: a query the parser chokes on is a bad query, not the end of the run.
        """
        try:
            return self._check(sql)
        except RecursionError as err:
            raise GuardrailViolation(
                ViolationCode.PARSE_ERROR, "The query is nested too deeply to check."
            ) from err

    def _check(self, sql: str) -> GuardResult:
        tree = self._parse_single(sql)
        self._assert_select(tree)

        warnings: list[str] = []
        # Functions first. `read_csv('/etc/passwd')` in a FROM clause parses as a Table whose
        # name is not on the allowlist, so checking tables first reported TABLE_NOT_ALLOWED and
        # FORBIDDEN_FUNCTIONS was never reached. Deleting the entire denylist broke no test
        # (docs/AUDIT.md, R2-7), because the test accepted either violation code.
        self._check_functions(tree)
        self._check_recursion(tree)
        self._check_inline_rows(tree)
        self._check_tables(tree)
        self._check_table_source(tree)
        if not self.config.allow_star:
            self._check_star(tree)
        self._check_projected_literals(tree)
        if self.config.require_registered_aggregates and self.config.allowed_aggregates:
            self._check_aggregates(tree)

        lineage = self._trace(tree)
        if self.config.require_registered_aggregates and self.config.allowed_aggregates:
            self._check_combinations(lineage)
        starred = any(not isinstance(s.parent, exp.Func) for s in tree.find_all(exp.Star))
        unlicensed = frozenset() if starred else lineage.unlicensed_outputs()
        width = None if starred else lineage.width

        tree = self._enforce_limit(tree, warnings)
        return GuardResult(
            sql=tree.sql(dialect=DIALECT, pretty=True),
            warnings=warnings,
            unlicensed=unlicensed,
            width=width,
        )

    # ------------------------------------------------------------------ rules

    @staticmethod
    def _parse_single(sql: str) -> exp.Expression:
        try:
            statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
        except SqlglotError as err:  # an unclosed quote is a TokenError, not a ParseError
            raise GuardrailViolation(
                ViolationCode.PARSE_ERROR, f"Query is not valid DuckDB SQL: {err}"
            ) from err
        if not statements:
            raise GuardrailViolation(ViolationCode.PARSE_ERROR, "Empty query.")
        if len(statements) > 1:
            raise GuardrailViolation(
                ViolationCode.MULTIPLE_STATEMENTS,
                f"Expected exactly one statement, found {len(statements)}. "
                "Statement batching is how a SELECT smuggles a DROP.",
            )
        return cast(exp.Expression, statements[0])

    @staticmethod
    def _assert_select(tree: exp.Expression) -> None:
        readonly = (exp.Select, exp.Union, exp.Except, exp.Intersect, exp.Subquery)
        if not isinstance(tree, readonly):
            kind = type(tree).__name__.upper()
            raise GuardrailViolation(
                ViolationCode.NOT_A_SELECT,
                f"Only read-only SELECT statements are permitted; got {kind}.",
            )
        for node in tree.find_all(exp.Expression):
            if isinstance(
                node,
                (
                    exp.Insert,
                    exp.Update,
                    exp.Delete,
                    exp.Drop,
                    exp.Create,
                    exp.Alter,
                    exp.Merge,
                    exp.Command,
                    exp.Copy,
                    exp.Set,
                    exp.Use,
                ),
            ):
                raise GuardrailViolation(
                    ViolationCode.NOT_A_SELECT,
                    f"Statement contains a {type(node).__name__.upper()} node.",
                )

    def _check_tables(self, tree: exp.Expression) -> None:
        cte_names = {c.alias_or_name for c in tree.find_all(exp.CTE)}
        for table in tree.find_all(exp.Table):
            if table.name in cte_names and not table.db:
                continue
            qualified = f"{table.db}.{table.name}" if table.db else table.name
            allowed = (
                qualified in self.config.allowed_tables
                if table.db
                else table.name in self.config.allowed_bare_tables
            )
            if not allowed:
                raise GuardrailViolation(
                    ViolationCode.TABLE_NOT_ALLOWED,
                    f"Table {qualified!r} is not on the allowlist. Permitted: "
                    f"{sorted(self.config.allowed_tables)}",
                )

    @staticmethod
    def _check_recursion(tree: exp.Expression) -> None:
        """Reject ``WITH RECURSIVE``. It is a loop, and a loop can count to any number.

        The marts hold no hierarchy to walk, so nothing the agent is asked needs one.
        """
        if any(node.args.get("recursive") for node in tree.find_all(exp.With)):
            raise GuardrailViolation(
                ViolationCode.RECURSION_NOT_ALLOWED,
                "WITH RECURSIVE generates rows that the warehouse never held. Use ordinary "
                "CTEs over the allowlisted tables.",
            )

    @staticmethod
    def _check_inline_rows(tree: exp.Expression) -> None:
        """Reject rows the query supplies to itself.

        ``FROM (VALUES (412000)) t(spend), some_mart`` names a real table and projects no
        literal, so both of the rules below pass it, and the model's own number comes back as
        a row. Even an unused one can multiply every ``sum`` through a cross join.
        """
        inline = tree.find(exp.Values, exp.Unnest, exp.Lateral, exp.GenerateSeries)
        if inline is not None:
            raise GuardrailViolation(
                ViolationCode.TABLE_NOT_ALLOWED,
                f"{type(inline).__name__.upper()} puts rows into the query that the warehouse "
                "never held. Read from an allowlisted table instead.",
            )

    @staticmethod
    def _check_table_source(tree: exp.Expression) -> None:
        """Require a real table somewhere in the query.

        Grounding trusts values returned by this guarded path. A tableless query is not a
        warehouse observation, so permitting ``SELECT <model supplied number>`` would let the
        model manufacture the evidence used to approve its own answer.
        """
        cte_names = {c.alias_or_name for c in tree.find_all(exp.CTE)}
        base_tables = [
            table
            for table in tree.find_all(exp.Table)
            if table.db or table.name not in cte_names
        ]
        if not base_tables:
            raise GuardrailViolation(
                ViolationCode.TABLE_REQUIRED,
                "A grounded query must read an allowlisted warehouse table. Constant-only "
                "SELECT statements cannot establish facts.",
            )

    @staticmethod
    def _check_projected_literals(tree: exp.Expression) -> None:
        """Reject model supplied numbers projected as if the warehouse produced them.

        Numeric literals remain valid in filters, limits, grouping ordinals, and the zero
        denominator of ``NULLIF``. They are forbidden in result expressions because every
        numeric result becomes grounding evidence. The exception preserves governed ratio
        expressions such as ``sum(revenue) / nullif(sum(spend), 0)``.
        """
        for select in tree.find_all(exp.Select):
            for projection in select.expressions:
                for literal in projection.find_all(exp.Literal):
                    if not literal.is_number:
                        continue
                    parent = literal.parent
                    safe_nullif_zero = (
                        literal.this == "0"
                        and isinstance(parent, exp.Nullif)
                        and parent.args.get("expression") is literal
                    )
                    if safe_nullif_zero:
                        continue
                    raise GuardrailViolation(
                        ViolationCode.LITERAL_PROJECTION,
                        f"Numeric literal {literal.sql()!r} is projected into the result. "
                        "Only values derived from warehouse columns may become grounding "
                        "facts.",
                    )

    @staticmethod
    def _check_functions(tree: exp.Expression) -> None:
        for node in tree.find_all(exp.Anonymous):
            name = str(node.this).lower()
            if name in FORBIDDEN_FUNCTIONS:
                raise GuardrailViolation(
                    ViolationCode.FUNCTION_NOT_ALLOWED,
                    f"Function {name!r} can reach the filesystem or the network.",
                )
        for func in tree.find_all(exp.Func):
            func_name = getattr(func, "sql_name", lambda: "")().lower()
            if func_name in FORBIDDEN_FUNCTIONS:
                raise GuardrailViolation(
                    ViolationCode.FUNCTION_NOT_ALLOWED, f"Function {func_name!r} is forbidden."
                )

    @staticmethod
    def _check_star(tree: exp.Expression) -> None:
        """Reject projected stars (``select *``, ``select t.*``) but not ``count(*)``.

        The distinction is the parent node: a star inside a function is an arity marker,
        a star in a projection is an unbounded column read.
        """
        for star in tree.find_all(exp.Star):
            parent = star.parent
            if isinstance(parent, exp.Func):
                continue
            raise GuardrailViolation(
                ViolationCode.STAR_NOT_ALLOWED,
                "SELECT * is not permitted: name the columns you intend to read.",
            )

    def _check_aggregates(self, tree: exp.Expression) -> None:
        allowed = self.config.allowed_aggregates
        for node in tree.find_all(exp.AggFunc):
            rendered = node.sql(dialect=DIALECT).lower()
            if rendered in allowed:
                continue
            if isinstance(node, exp.Count) and isinstance(node.this, exp.Star):
                continue  # count(*) is a row count, not a metric
            raise GuardrailViolation(
                ViolationCode.UNREGISTERED_AGGREGATE,
                f"Aggregate {rendered!r} is not an atom of any registered metric. "
                "Metrics are defined once, in semantic/metrics.yml. In particular, an "
                "average of a per-row ratio is not the ratio of the sums, and is wrong.",
            )

    @staticmethod
    def _trace(tree: exp.Expression) -> Lineage:
        try:
            return Lineage(tree)
        except SqlglotError as err:
            raise GuardrailViolation(
                ViolationCode.PARSE_ERROR, f"Could not resolve the names in this query: {err}"
            ) from err

    def _check_combinations(self, lineage: Lineage) -> None:
        """Reject metrics assembled from registered parts.

        The atom rule checks the pieces. This checks how they are put together, through
        subqueries and aliases, because an invented metric is usually one division away.
        """
        try:
            lineage.check_combinations(
                self.config.allowed_aggregates, self.config.registered_ratios
            )
        except UnregisteredCombinationError as err:
            raise GuardrailViolation(
                ViolationCode.UNREGISTERED_COMBINATION,
                f"{err.expression!r} combines measures in a way no registered metric defines. "
                "Call list_metrics and use a registered metric. If none fits, say that the "
                "metric is not defined instead of inventing it.",
            ) from err

    @staticmethod
    def _apply_limit(tree: exp.Expression, n: int) -> exp.Expression:
        """Attach a LIMIT. Set operations must be wrapped in a subquery first."""
        if isinstance(tree, exp.Select):
            return cast(exp.Expression, tree.limit(n))
        wrapped = cast(exp.Query, tree).subquery("_limited")
        limited: exp.Expression = exp.select("*").from_(wrapped).limit(n)
        return limited

    def _enforce_limit(self, tree: exp.Expression, warnings: list[str]) -> exp.Expression:
        limit = tree.args.get("limit")
        if limit is None:
            return self._apply_limit(tree, self.config.default_limit)
        try:
            value = int(limit.expression.name)
        except (AttributeError, ValueError):
            warnings.append("Non-literal LIMIT; clamping to max_limit.")
            return self._apply_limit(tree, self.config.max_limit)
        if value > self.config.max_limit:
            warnings.append(
                f"LIMIT {value} exceeds max_limit {self.config.max_limit}; clamped."
            )
            return self._apply_limit(tree, self.config.max_limit)
        return tree


def guard_from_semantic_layer(layer: SemanticLayer, **overrides: object) -> SqlGuard:
    """Build a guard whose allowlists of aggregates and ratios come from the semantic layer.

    Build every production guard this way. A guard given the aggregates and not the ratios
    refuses each two-measure ratio, ROAS included.
    """
    return SqlGuard(
        SqlGuardConfig(
            allowed_aggregates=layer.aggregate_atoms(),
            registered_ratios=layer.registered_ratios(),
            **overrides,  # type: ignore[arg-type]
        )
    )
