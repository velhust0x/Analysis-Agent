#!/usr/bin/env python3
"""
Batch Runner — Analysis Agent
==============================
Processes every qualifying app in a CSV through the LLM, one row at a time.

Pipeline per app:
  CSV row → filter → [skip if checkpointed] → LLM (3 ideas)
          → JSON parse + validate → save 3 .md files → checkpoint

Output structure:
  output_reports/
  └── {App_Slug}/
      ├── Idea_1_{App_Slug}.md    🔧 Direct Improvement
      ├── Idea_2_{App_Slug}.md    🔀 Pivot Category
      └── Idea_3_{App_Slug}.md    🏗️ Platform / B2B API

Usage:
  python batch.py UNIFIED_MARKET_DATA_OLD.csv
  python batch.py data.csv --min-revenue 5000 --max-rating 4.0 --sleep 6
  python batch.py data.csv --dry-run          # preview only, no LLM calls
  python batch.py data.csv --reset            # ignore checkpoint, re-run all
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

load_dotenv()

app     = typer.Typer(add_completion=False, help="Batch runner — process every qualifying CSV row through the Analysis Agent")
console = Console()

# ── Defaults (overridable via CLI flags or .env) ──────────────────────────────
DEFAULT_MIN_REVENUE = float(os.getenv("BATCH_MIN_REVENUE",   "1000"))
DEFAULT_MAX_RATING  = float(os.getenv("BATCH_MAX_RATING",    "4.2"))
DEFAULT_SLEEP       = float(os.getenv("BATCH_SLEEP_SECONDS", "4.5"))
OUTPUT_ROOT         = Path(__file__).parent / "output_reports"
CHECKPOINT_FILE     = Path(__file__).parent / "processed.log"


# ── File helpers ──────────────────────────────────────────────────────────────
def _sanitize(name: str) -> str:
    """'Evernote - Note Organizer!' → 'Evernote_Note_Organizer'"""
    slug = re.sub(r"[\s\-]+", "_", name)
    slug = re.sub(r"[^\w]",   "",  slug)
    slug = re.sub(r"_+",      "_", slug).strip("_")
    return slug[:45] or "App"


def _app_folder(app_title: str) -> Path:
    """Create and return output_reports/{App_Slug}/"""
    folder = OUTPUT_ROOT / _sanitize(app_title)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _idea_filepath(idx: int, app_title: str) -> Path:
    """
    output_reports/{App_Slug}/Idea_{n}_{App_Slug}.md
    Appends _2, _3 … if the file already exists.
    """
    folder = _app_folder(app_title)
    slug   = _sanitize(app_title)
    base   = folder / f"Idea_{idx}_{slug}.md"
    if not base.exists():
        return base
    counter = 2
    while True:
        candidate = folder / f"Idea_{idx}_{slug}_{counter}.md"
        if not candidate.exists():
            return candidate
        counter += 1


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def _load_checkpoint(path: Path) -> set[str]:
    """Return the set of app_ids already processed (from processed.log)."""
    if not path.exists():
        return set()
    processed: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            processed.add(line.split("\t")[0])
    return processed


def _init_checkpoint(path: Path) -> None:
    """Create processed.log with a header comment if it doesn't exist."""
    if not path.exists():
        path.write_text(
            "# Analysis Agent — Batch Checkpoint\n"
            "# Format: app_id<TAB>processed_at<TAB>n_ideas<TAB>app_title\n"
            "# Delete this file (or use --reset) to re-process all apps.\n",
            encoding="utf-8",
        )


def _write_checkpoint(path: Path, app_id: str, app_title: str, n_ideas: int) -> None:
    """Append one successfully-processed app to the checkpoint log."""
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"{app_id}\t{ts}\t{n_ideas} ideas\t{app_title}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


# ── ETA helper ────────────────────────────────────────────────────────────────
def _eta_str(done: int, total: int, elapsed_secs: float, sleep_secs: float) -> str:
    avg  = (elapsed_secs / done) if done > 0 else (sleep_secs + 30)
    secs = int(avg * (total - done))
    h, r = divmod(secs, 3600)
    m, s = divmod(r, 60)
    if h:   return f"{h}h {m}m"
    if m:   return f"{m}m {s}s"
    return f"{s}s"


# ── Preview table ─────────────────────────────────────────────────────────────
def _print_preview(rows: list[dict], skipped: int, dry_run: bool) -> None:
    label = f"{'🔍 DRY RUN — ' if dry_run else ''}Qualifying Apps"
    table = Table(title=f"[bold]{label}[/bold]  ·  {len(rows)} to process"
                  + (f"  ·  [dim]{skipped} already done[/dim]" if skipped else ""),
                  box=box.ROUNDED, show_lines=True, header_style="bold")
    table.add_column("#",         width=4,  justify="right", style="dim")
    table.add_column("Title",     max_width=32, style="bold cyan")
    table.add_column("Category",  max_width=20, style="magenta")
    table.add_column("Rating",    width=8,  justify="center")
    table.add_column("Rev/Month", width=12, justify="right", style="green")
    table.add_column("Signals",   max_width=28)

    for i, r in enumerate(rows, 1):
        table.add_row(
            str(i),
            str(r.get("title", ""))[:32],
            str(r.get("category", "")),
            f"★ {r.get('rating', 0):.2f}",
            str(r.get("revenue_fmt", "N/A")),
            str(r.get("signal_tags", "—")),
        )
    console.print(table)
    console.print()


# ── Main command ──────────────────────────────────────────────────────────────
@app.command()
def run(
    csv_file: Path = typer.Argument(..., help="Path to app-store CSV file"),
    min_revenue: float = typer.Option(DEFAULT_MIN_REVENUE, "--min-revenue",
        help="Minimum est_monthly_revenue to include an app"),
    max_rating: float = typer.Option(DEFAULT_MAX_RATING, "--max-rating",
        help="Maximum rating threshold (pain signal)"),
    sleep: float = typer.Option(DEFAULT_SLEEP, "--sleep",
        help="Seconds between API calls (avoids 429 rate-limit)"),
    provider: str = typer.Option(os.getenv("LLM_PROVIDER", "google"), "--provider",
        help="LLM provider: google | openai | anthropic"),
    checkpoint: Path = typer.Option(CHECKPOINT_FILE, "--checkpoint",
        help="Path to the checkpoint log file"),
    dry_run: bool = typer.Option(False, "--dry-run",
        help="Preview qualifying apps without making any LLM calls"),
    reset: bool = typer.Option(False, "--reset",
        help="Ignore the checkpoint — re-process all apps from scratch"),
) -> None:
    """
    Batch-process every qualifying app in a CSV.
    Generates 3 startup idea files per app inside output_reports/{App_Slug}/.
    """
    os.environ["LLM_PROVIDER"] = provider

    console.print(Panel.fit(
        "[bold green]Analysis Agent — Batch Runner[/bold green]\n"
        "[dim]Filter → Loop → Rate-limit → 3 files per app → Checkpoint[/dim]",
        border_style="bright_green", padding=(0, 2),
    ))
    console.print()

    # ── 1. Load & filter ────────────────────────────────────────────────────
    console.print(
        f"[dim]Loading[/dim] [cyan]{csv_file}[/cyan]  "
        f"[dim](revenue > ${min_revenue:,.0f}  &  rating < {max_rating})[/dim]"
    )
    try:
        from csv_parser import load_filtered
        all_rows = load_filtered(csv_file, min_revenue=min_revenue, max_rating=max_rating)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Load error:[/bold red] {exc}")
        raise typer.Exit(1)

    if not all_rows:
        console.print("[yellow]No rows match the filter. Try --min-revenue or --max-rating.[/yellow]")
        raise typer.Exit(0)

    # ── 2. Checkpoint — skip already-processed apps ─────────────────────────
    _init_checkpoint(checkpoint)
    done_ids: set[str] = set() if reset else _load_checkpoint(checkpoint)
    pending  = [r for r in all_rows if r.get("app_id", "") not in done_ids]
    skipped  = len(all_rows) - len(pending)

    console.print(
        f"[green]✓[/green] [bold]{len(all_rows)}[/bold] apps qualify  ·  "
        f"[yellow]{skipped}[/yellow] already done  ·  "
        f"[bold cyan]{len(pending)}[/bold cyan] to process\n"
    )

    if not pending:
        console.print("[green]All qualifying apps already processed. Use --reset to re-run.[/green]")
        raise typer.Exit(0)

    _print_preview(pending, skipped, dry_run)

    if dry_run:
        total_time = timedelta(seconds=int(len(pending) * (sleep + 30)))
        console.print(
            f"[bold yellow]DRY RUN — no LLM calls made.[/bold yellow]  "
            f"[dim]Estimated batch time: ~{total_time}[/dim]\n"
            "[dim]Remove --dry-run to start.[/dim]"
        )
        raise typer.Exit(0)

    # ── 3. Import LLM dependencies ──────────────────────────────────────────
    try:
        from agent import analyse, idea_to_markdown
    except ImportError as exc:
        console.print(f"[bold red]Import error:[/bold red] {exc}")
        raise typer.Exit(1)

    # ── 4. Batch loop ────────────────────────────────────────────────────────
    total       = len(pending)
    start_time  = time.monotonic()
    success_cnt = 0
    error_cnt   = 0
    all_saved:  list[Path] = []

    with Progress(
        SpinnerColumn(),
        MofNCompleteColumn(),
        BarColumn(bar_width=28),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TextColumn("·"),
        TimeRemainingColumn(),
        TextColumn("  [dim]{task.description}[/dim]"),
        console=console,
        transient=False,
    ) as progress:
        task_id = progress.add_task("Starting…", total=total)

        for idx, row in enumerate(pending):
            app_id    = row.get("app_id", f"row_{idx}")
            app_title = row.get("title", "Unknown")
            elapsed   = time.monotonic() - start_time
            eta       = _eta_str(idx, total, elapsed, sleep)

            progress.update(
                task_id,
                description=(
                    f"[{idx+1}/{total}]  "
                    f"[cyan]{app_title[:35]}[/cyan]  "
                    f"· ETA [yellow]{eta}[/yellow]"
                ),
            )

            # ── call LLM ────────────────────────────────────────────────────
            try:
                ideas = analyse([row])
            except Exception as exc:
                error_cnt += 1
                console.print(
                    f"\n  [bold red]✗[/bold red] [{idx+1}/{total}] "
                    f"[cyan]{app_title}[/cyan] — {exc}\n"
                )
                progress.advance(task_id)
                if idx < total - 1:
                    time.sleep(sleep)
                continue

            # ── save each idea as a separate .md file ────────────────────────
            saved_for_app: list[Path] = []
            for idea_idx, idea in enumerate(ideas, 1):
                md        = idea_to_markdown(idea)
                save_path = _idea_filepath(idea_idx, app_title)
                save_path.write_text(md, encoding="utf-8")
                saved_for_app.append(save_path)
                all_saved.append(save_path)

            # ── checkpoint ───────────────────────────────────────────────────
            _write_checkpoint(checkpoint, app_id, app_title, len(ideas))
            success_cnt += 1

            folder_rel = saved_for_app[0].parent.relative_to(OUTPUT_ROOT.parent)
            console.print(
                f"  [green]✓[/green] [cyan]{app_title[:40]}[/cyan]  "
                f"→  [dim]{folder_rel}/[/dim]  "
                f"([bold]{len(ideas)}[/bold] files)"
            )

            progress.advance(task_id)

            # ── rate-limit sleep (skip after last item) ───────────────────────
            if idx < total - 1:
                time.sleep(sleep)

    # ── 5. Final summary ─────────────────────────────────────────────────────
    elapsed_total = timedelta(seconds=int(time.monotonic() - start_time))
    lines = [
        f"[bold green]✅ {success_cnt}/{total} apps processed[/bold green]",
        f"[dim]Elapsed: {elapsed_total}  ·  {len(all_saved)} .md files created[/dim]",
        f"[dim]Output:     {OUTPUT_ROOT}/[/dim]",
        f"[dim]Checkpoint: {checkpoint}[/dim]",
    ]
    if error_cnt:
        lines.append(f"[bold red]⚠ {error_cnt} app(s) failed — see output above.[/bold red]")

    console.print()
    console.print(Panel("\n".join(lines), border_style="green", title="Batch Complete", padding=(1, 2)))


if __name__ == "__main__":
    app()
