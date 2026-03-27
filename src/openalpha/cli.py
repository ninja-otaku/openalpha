"""
OpenAlpha CLI -- Phase 1.

Commands
--------
openalpha run          Print a SignalMetadata template.
openalpha leaderboard  Show the signal leaderboard from the registry.
"""
from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from openalpha.core import DuckDBSignalRegistry, SignalMetadata

app = typer.Typer(name="openalpha", help="LLM-powered systematic signal generation framework.")
console = Console()

_DEFAULT_DB = "openalpha_signals.duckdb"


@app.command()
def run(
    hypothesis: str = typer.Option(..., "--hypothesis", "-h", help="Hypothesis text for the signal."),
    ticker: str = typer.Option("SPY", "--ticker", "-t", help="Ticker symbol."),
) -> None:
    """Print a SignalMetadata template for the given hypothesis and ticker."""
    template = SignalMetadata(
        name="<signal_name>",
        hypothesis_text=hypothesis,
        features_used=[],
        is_oos=False,
        sharpe_raw=0.0,
        sharpe_dsr=0.0,
        n_trades=0,
        start_date="YYYY-MM-DD",
        end_date="YYYY-MM-DD",
        ticker=ticker,
    )
    console.print_json(template.model_dump_json(indent=2))


@app.command()
def leaderboard(
    db: str = typer.Option(_DEFAULT_DB, "--db", help="Path to DuckDB registry file."),
    top: int = typer.Option(20, "--top", "-n", help="Number of rows to show."),
) -> None:
    """Show the signal leaderboard sorted by DSR Sharpe (descending)."""
    registry = DuckDBSignalRegistry(db_path=db)
    df = registry.get_leaderboard()

    if df.empty:
        console.print("[yellow]No signals in registry.[/yellow]")
        raise typer.Exit()

    df = df.head(top)

    table = Table(title="OpenAlpha Leaderboard", show_lines=True)
    for col in df.columns:
        table.add_column(col, overflow="fold")

    for _, row in df.iterrows():
        table.add_row(*[str(v) for v in row.values])

    console.print(table)
