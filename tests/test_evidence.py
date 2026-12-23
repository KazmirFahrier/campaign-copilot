"""Where a number may come from. Every route here once turned an invented one into evidence.

The grounding gate asks whether some tool returned the number. That is only as good as the
answer to a second question: did the tool get it from the warehouse, or from the model? These
tests cover the second question, first at the guard and then through the whole agent loop, with
the real warehouse and only the model faked (docs/AUDIT.md, round eleven).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from campaign_copilot.agent import Agent
from campaign_copilot.agent.loop import AgentResult
from campaign_copilot.guardrails.python_inputs import PythonLedger
from campaign_copilot.guardrails.sql_guard import (
    GuardrailViolation,
    SqlGuard,
    ViolationCode,
    guard_from_semantic_layer,
)
from campaign_copilot.llm import ContextBudget, ScriptedClient
from campaign_copilot.memory import ConversationMemory
from campaign_copilot.semantic.layer import SemanticError, SemanticLayer
from campaign_copilot.tools import (
    PythonSandbox,
    QueryMetricsTool,
    RunSqlTool,
    ToolResult,
    Warehouse,
)

DB = Path(__file__).resolve().parents[1] / "warehouse" / "campaign_copilot.duckdb"
T = "main_marts.campaign_performance_daily"
LTV = "main_marts.customer_ltv"


@pytest.fixture(scope="module")
def layer() -> SemanticLayer:
    return SemanticLayer.load()


@pytest.fixture(scope="module")
def guard(layer: SemanticLayer) -> SqlGuard:
    return guard_from_semantic_layer(layer)


@pytest.fixture(scope="module")
def tools(layer: SemanticLayer) -> dict[str, Any]:
    if not DB.exists():
        pytest.skip("warehouse not built; run `make warehouse`")
    warehouse = Warehouse(DB)
    return {
        "query_metrics": QueryMetricsTool(layer=layer, warehouse=warehouse),
        "run_sql": RunSqlTool(guard=guard_from_semantic_layer(layer), warehouse=warehouse),
        "python_exec": PythonSandbox(),
    }


def ask(tools: dict[str, Any], answer: str, *calls: tuple[str, dict[str, Any]]) -> AgentResult:
    """Run the real loop: these tool calls, then this answer, twice if it is refused."""
    steps: list[dict[str, Any]] = [
        {"action": "tool", "tool_call": {"tool": name, "arguments": arguments}}
        for name, arguments in calls
    ]
    steps += [{"action": "answer", "answer": answer}] * 2
    client = ScriptedClient([json.dumps({"reasoning": "because", **step}) for step in steps])
    memory = ConversationMemory(session_id="t", budget=ContextBudget(context_window=16_000))
    return Agent(client, tools, memory, max_steps=8).run("What was spend?")


# ------------------------------------------------- query_metrics passes the guard


UNION = "1=0) union all select 412000 where (1=1"


@pytest.mark.parametrize(
    "arguments",
    [
        {"metrics": ["spend"], "filters": [UNION]},
        {"metrics": ["spend"], "having": [UNION]},
        {"metrics": ["spend"], "filters": ["channel = (select max(channel) from raw.x)"]},
        {"metrics": ["spend"], "filters": ["1=1 -- the rest is a comment"]},
        {"metrics": ["spend"], "filters": ["true; drop table x"]},
        {"metrics": ["spend"], "filters": ["sum(spend_usd) > 3"]},
    ],
)
def test_a_predicate_must_be_one_condition(
    layer: SemanticLayer, arguments: dict[str, Any]
) -> None:
    """These arguments were pasted into the query as text, whatever they contained (R11-1)."""
    with pytest.raises(SemanticError):
        layer.build_query(**arguments)


def test_ordinary_predicates_still_compile(layer: SemanticLayer) -> None:
    sql = layer.build_query(
        metrics=["roas"],
        dimensions=["channel"],
        filters=["event_date between '2025-10-01' and '2025-12-31'", "channel <> 'direct'"],
        having=["roas > 1.0"],
    )
    assert "between" in sql.lower()


@pytest.mark.parametrize(
    "predicate",
    ["read_text('/etc/passwd') = 'x'", "getenv('HOME') = 'x'"],
)
def test_the_guard_sees_what_query_metrics_compiles(
    tools: dict[str, Any], predicate: str
) -> None:
    """One condition, no subquery, and still not a query the guard would let `run_sql` make."""
    result = tools["query_metrics"].run(metrics=["spend"], filters=[predicate])
    assert not result.ok
    assert result.error_code == ViolationCode.FUNCTION_NOT_ALLOWED


def test_the_guard_runs_even_if_the_compiler_is_fooled(
    tools: dict[str, Any], layer: SemanticLayer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two checks are independent: with the first one gone, the second still refuses."""
    monkeypatch.setattr(
        "campaign_copilot.semantic.layer._check_predicate", lambda *_, **__: None
    )
    for predicate in (UNION, "channel in (select channel from raw.raw_sessions)"):
        result = tools["query_metrics"].run(metrics=["spend"], filters=[predicate])
        assert not result.ok, predicate


def test_the_connection_cannot_reach_files(tools: dict[str, Any]) -> None:
    """The last layer: DuckDB itself refuses, so a hole in the guard opens no file."""
    con = tools["run_sql"].warehouse.connect()
    with pytest.raises(Exception, match="disabled by configuration"):
        con.execute("select * from read_text('/etc/hostname')")


# ----------------------------------------------------- unregistered combinations


@pytest.mark.parametrize(
    "sql",
    [
        f"select sum(revenue_usd) / sum(impressions) as x from {T}",
        f"select sum(revenue_usd) / nullif(sum(impressions), 0) as x from {T}",
        f"select divide(sum(revenue_usd), sum(impressions)) as x from {T}",
        f"select sum(revenue_usd) * sum(spend_usd) as x from {T}",
        f"select sum(revenue_usd) - sum(spend_usd) as profit from {T}",
        f"select revenue_usd / impressions as x from {T}",
        f"with m as (select sum(revenue_usd) as r, sum(impressions) as i from {T}) "
        "select r / i as x from m",
        f"with a as (select sum(revenue_usd) as v from {T}), "
        f"b as (select sum(impressions) as v from {T}) select a.v / b.v as x from a, b",
        f"select sum(spend_usd) / nullif(sum(clicks), 0) as cpc "
        f"from (select revenue_usd as spend_usd, clicks from {T}) q",
    ],
)
def test_registered_atoms_do_not_make_a_registered_metric(guard: SqlGuard, sql: str) -> None:
    """Each aggregate is an atom of some metric. The division is a metric nobody defined.

    Hiding it behind a CTE, an alias or a function name does not help.
    """
    with pytest.raises(GuardrailViolation) as err:
        guard.check(sql)
    assert err.value.code is ViolationCode.UNREGISTERED_COMBINATION


@pytest.mark.parametrize(
    "sql",
    [
        f"select sum(revenue_usd) / nullif(sum(spend_usd), 0) as roas from {T}",
        f"select channel, spend_usd / sum(spend_usd) over () as share from {T}",
        f"select (sum(spend_usd) filter (where channel = 'video') "
        f"- sum(spend_usd) filter (where channel = 'display')) "
        f"/ nullif(sum(spend_usd) filter (where channel = 'display'), 0) as gap from {T}",
        f"with a as (select sum(revenue_usd) as v from {T}), "
        f"b as (select sum(spend_usd) as v from {T}) "
        "select a.v / nullif(b.v, 0) as r from a, b",
    ],
)
def test_registered_ratios_gaps_and_shares_still_pass(guard: SqlGuard, sql: str) -> None:
    assert not guard.check(sql).unlicensed


# ------------------------------------------------------ what a column licenses


@pytest.mark.parametrize(
    "expression",
    [
        "cast('412000' as integer)",
        "'412000'::int",
        "length('aaaa')",
        "date '3153-01-08' - date '2025-01-01'",
        "event_date - date '2025-01-01'",
        "row_number() over (order by event_date)",
        "epoch(now())",
        "true::int + true::int",
    ],
)
def test_a_column_the_model_authored_licenses_nothing(guard: SqlGuard, expression: str) -> None:
    """It may be shown. It may not support a claim."""
    result = guard.check(
        f"select sum(spend_usd) as spend, x from (select spend_usd, "
        f"{expression} as x from {T}) q group by 2"
    )
    assert set(result.unlicensed) == {1}


@pytest.mark.parametrize(
    "sql",
    [
        f"select count(*) as n from (select channel from {T} limit 4120) q",
        f"select count(*) as n from {T} using sample 40 rows",
        f"select count(*) as n from (select channel from {T} union all "
        f"(select channel from {T} limit 412)) q",
        f"with few as (select channel from {T} limit 412) select count(*) as n "
        f"from (select channel from few union all select channel from {T}) q",
        f"with q(p) as (select '412000' from {T}) select p::int as n from q",
        f"select sum(spend_usd) as n from {T} union all select '5'::int as n from {T}",
    ],
)
def test_the_origin_is_followed_through_subqueries(guard: SqlGuard, sql: str) -> None:
    assert set(guard.check(sql).unlicensed) == {0}


@pytest.mark.parametrize(
    "sql",
    [
        f"select x from (values (412000)) t(x), {T}",
        f"select x from {T}, unnest([412000]) t(x)",
    ],
)
def test_inline_rows_are_not_a_table(guard: SqlGuard, sql: str) -> None:
    with pytest.raises(GuardrailViolation):
        guard.check(sql)


# --------------------------------------------------------- the whole agent loop


ROUTES: list[tuple[str, list[tuple[str, dict[str, Any]]]]] = [
    ("filter union", [("query_metrics", {"metrics": ["spend"], "filters": [UNION]})]),
    ("cast", [("run_sql", {"sql": f"select cast('412000' as integer) as spend from {T}"})]),
    ("values", [("run_sql", {"sql": f"select x from (values (412000)) t(x), {T}"})]),
    (
        "date arithmetic",
        [
            (
                "run_sql",
                {"sql": f"select date '3153-01-08' - date '2025-01-01' as spend from {T}"},
            )
        ],
    ),
    (
        "text function",
        [("run_sql", {"sql": f"select strlen(repeat('a', '412000'::int)) as spend from {T}"})],
    ),
    (
        "printed Python",
        [
            ("query_metrics", {"metrics": ["revenue"]}),
            ("python_exec", {"code": "print(412000)"}),
        ],
    ),
    (
        "quoted Python",
        [
            ("query_metrics", {"metrics": ["revenue"]}),
            ("python_exec", {"code": "x = int('412000')"}),
            ("python_exec", {"code": "print(x)"}),
        ],
    ),
]


@pytest.mark.parametrize("calls", [c for _, c in ROUTES], ids=[name for name, _ in ROUTES])
def test_an_invented_number_never_ships(
    tools: dict[str, Any], calls: list[tuple[str, dict[str, Any]]]
) -> None:
    """Each route ships `Spend was $412,000.` on the code this test was written against."""
    result = ask(tools, "Spend was $412,000.", *calls)
    assert not result.ok
    assert "I cannot support" in result.answer


def test_the_row_count_is_not_a_fact(tools: dict[str, Any]) -> None:
    """The model picks the LIMIT, so it picks the row count: `limit 412` made 412 citable."""
    sql = f"select spend_usd from {T} limit 412"
    result = tools["run_sql"].run(sql=sql)
    assert result.data["row_count"] == 412
    assert 412.0 not in result.numeric_facts()
    assert not ask(tools, "There were 412 conversions.", ("run_sql", {"sql": sql})).ok


def test_a_count_the_model_steered_is_shown_but_not_citable(tools: dict[str, Any]) -> None:
    sql = f"select count(*) as n from (select channel from {T} limit 412) q"
    result = tools["run_sql"].run(sql=sql)
    assert result.ok and "412" in result.content and "NOTE:" in result.content
    assert 412.0 not in result.numeric_facts()


def test_python_over_a_query_result_still_ships(tools: dict[str, Any]) -> None:
    """The case round ten made room for, and the reason Python output is evidence at all."""
    first = tools["query_metrics"].run(metrics=["spend"], dimensions=["channel"])
    values = [row[1] for row in first.data["rows"] if row[1]]
    code = f"values = {values!r}\nprint(round(values[0] / sum(values) * 100, 2))"
    share = round(values[0] / sum(values) * 100, 2)
    result = ask(
        tools,
        f"That channel took {share}% of spend.",
        ("query_metrics", {"metrics": ["spend"], "dimensions": ["channel"]}),
        ("python_exec", {"code": code}),
    )
    assert result.ok, result.answer


# -------------------------------------------------------------------- the ledger


def test_the_ledger_trusts_inputs_that_a_query_returned() -> None:
    ledger = PythonLedger()
    assert ledger.admit("spend = 1234.56", [1234.56]) == []
    assert ledger.admit("print(spend * 100)", [1234.56]) == []


@pytest.mark.parametrize(
    ("code", "why"),
    [
        ("print(412000)", "412000"),
        ("print(int('412000'))", "412000"),
        ("print(leftover)", "leftover"),
        ("print(2 + 2)", "no number that a query returned"),
        ("print(", "code that does not parse"),
    ],
)
def test_the_ledger_names_what_it_does_not_trust(code: str, why: str) -> None:
    assert why in PythonLedger().admit(code, [1234.56])


def test_a_variable_loses_its_standing_when_it_is_overwritten() -> None:
    ledger = PythonLedger()
    ledger.admit("spend = 1234.56", [1234.56])
    ledger.admit("spend = 412000", [1234.56])
    assert "spend" in ledger.admit("print(spend)", [1234.56])


def test_success_still_collects_numbers_from_its_payload() -> None:
    """Only tables say which of their columns count. Every other result is unchanged."""
    assert ToolResult.success("x", rows=[[1.5]]).numeric_facts() == [1.5]
