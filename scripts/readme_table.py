"""Write the channel table in README.md from the warehouse, or check that it is current.

The table was typed once and then described data that no longer existed: a NumPy release changed
the binomial generator, the same seed produced different clicks, and every figure in the README
moved while the text stood still (docs/AUDIT.md, R11-9). A number in prose needs the same thing
as a number in an answer, a query that produced it.

    python scripts/readme_table.py           # rewrite the block between the markers
    python scripts/readme_table.py --check   # exit 1 if it is out of date
"""

from __future__ import annotations

import sys
from pathlib import Path

from campaign_copilot.tools.sql import Warehouse

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DATABASE = ROOT / "warehouse" / "campaign_copilot.duckdb"
START, END = "<!-- channel-table:start -->", "<!-- channel-table:end -->"

QUERY = """
    select
        channel,
        sum(revenue_usd) / sum(spend_usd)                as ratio_of_sums,
        avg(revenue_usd / nullif(spend_usd, 0))          as average_of_ratios,
        sum(spend_usd)                                   as spend
    from main_marts.campaign_performance_daily
    where spend_usd > 0
    group by channel
    order by ratio_of_sums desc
"""


def render() -> str:
    """Render the block, markers included."""
    rows = Warehouse(DATABASE).connect().execute(QUERY).fetchall()
    errors = [average / ratio - 1 for _, ratio, average, _ in rows]
    lines = [
        START,
        "| channel | `sum(rev)/sum(spend)` | `avg(rev/spend)` | error |",
        "|---|---:|---:|---:|",
        *(
            f"| {channel} | {ratio:.3f} | {average:.3f} | **{error:+.1%}** |"
            for (channel, ratio, average, _), error in zip(rows, errors, strict=True)
        ),
        "",
        f"The error runs from {min(errors):+.1%} to {max(errors):+.1%} across "
        f"${sum(row[3] for row in rows) / 1e6:.2f}M of modelled spend.",
        END,
    ]
    return "\n".join(lines)


def main() -> int:
    """Rewrite the block, or compare it."""
    text = README.read_text(encoding="utf-8")
    before, rest = text.split(START, 1)
    after = rest.split(END, 1)[1]
    current = before + render() + after
    if "--check" in sys.argv[1:]:
        if current != text:
            print("README.md channel table is stale; run `make readme`", file=sys.stderr)
            return 1
        return 0
    README.write_text(current, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
