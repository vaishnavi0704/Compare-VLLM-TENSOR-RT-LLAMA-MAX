"""
utils/report.py — Console (rich table), JSON, and Markdown output.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Colour helpers (no rich required) ────────────────────────────────────────
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_RED    = "\033[91m"
_CYAN   = "\033[96m"
_BOLD   = "\033[1m"
_RESET  = "\033[0m"

def _col(text, code): return f"{code}{text}{_RESET}"
def ok(t):   return _col(t, _GREEN)
def warn(t): return _col(t, _YELLOW)
def bad(t):  return _col(t, _RED)
def bold(t): return _col(t, _BOLD)
def cyan(t): return _col(t, _CYAN)


def header(title: str):
    bar = "═" * (len(title) + 4)
    print(f"\n{_BOLD}╔{bar}╗")
    print(f"║  {title}  ║")
    print(f"╚{bar}╝{_RESET}\n")


def section(title: str):
    print(f"\n{_BOLD}{_CYAN}── {title} ──{_RESET}")


def result_row(engine: str, factor: str, value: Any, passed: bool | None = None):
    status = ""
    if passed is True:   status = ok("  PASS")
    elif passed is False: status = bad("  FAIL")
    val_str = str(value)
    print(f"  {bold(engine):<22} {factor:<40} {val_str:<30}{status}")


def print_table(rows: list[dict], columns: list[str]):
    """Simple ASCII table. rows = list of dicts."""
    widths = {c: max(len(c), max((len(str(r.get(c, ""))) for r in rows), default=0))
              for c in columns}
    sep = "+" + "+".join("-" * (widths[c] + 2) for c in columns) + "+"
    hdr = "|" + "|".join(f" {bold(c):<{widths[c]+8}} " for c in columns) + "|"
    print(sep)
    print(hdr)
    print(sep)
    for row in rows:
        line = "|" + "|".join(f" {str(row.get(c,'')):<{widths[c]}} " for c in columns) + "|"
        print(line)
    print(sep)


def save_json(benchmark_name: str, data: dict):
    ts = int(time.time())
    path = RESULTS_DIR / f"{benchmark_name}_{ts}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n{ok('✓')} Results saved → {path}")
    return path


def save_markdown(benchmark_name: str, rows: list[dict], columns: list[str]):
    ts = int(time.time())
    path = RESULTS_DIR / f"{benchmark_name}_{ts}.md"
    lines = [f"# {benchmark_name}\n",
             "| " + " | ".join(columns) + " |",
             "|" + "|".join(":---:" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    path.write_text("\n".join(lines))
    print(f"{ok('✓')} Markdown saved → {path}")
    return path