"""
run_all.py — Master benchmark runner.

Runs all 9 benchmark categories in sequence and produces:
  - Per-category JSON results in results/
  - Final summary table on stdout
  - results/final_summary.json

Usage:
  python run_all.py              # run all categories
  python run_all.py --cat 1 5 8  # run only categories 1, 5, 8
  python run_all.py --list       # list categories
"""

import sys, os, json, time, argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from utils.report import header, ok, bad, warn, bold, save_json, RESULTS_DIR
from configs.engines import ENGINES

CATEGORIES = [
    (1,  "Performance Optimizations",  "benchmarks.01_performance_optimizations"),
    (2,  "Quantization Support",       "benchmarks.02_quantization"),
    (3,  "Hardware Support",           "benchmarks.03_hardware_support"),
    (4,  "Model Support",              "benchmarks.04_model_support"),
    (5,  "API & Serving",              "benchmarks.05_api_serving"),
    (6,  "Developer Experience",       "benchmarks.06_developer_experience"),
    (7,  "Deployment & Production",    "benchmarks.07_deployment_production"),
    (8,  "Throughput & Latency",       "benchmarks.08_throughput_latency"),
    (9,  "Safety & Observability",     "benchmarks.09_safety_observability"),
]


def load_latest_results(category_nums: list[int]) -> dict:
    """Load the most recent JSON result file per category."""
    combined = {}
    for num, name, _ in CATEGORIES:
        if num not in category_nums:
            continue
        pattern = f"{num:02d}_"
        files = sorted(RESULTS_DIR.glob(f"*{pattern}*.json"), key=lambda f: f.stat().st_mtime)
        if files:
            with open(files[-1]) as f:
                combined[name] = json.load(f)
    return combined


def print_summary(all_results: dict):
    engine_names = [cfg.name for cfg in ENGINES if cfg.enabled]
    print(f"\n{'':=<80}")
    print(f"  {'FINAL SUMMARY':^76}")
    print(f"{'':=<80}")

    col = 22
    hdr = f"  {'Category':<32}" + "".join(f"{e[:col]:<{col}}" for e in engine_names)
    print(f"\n{bold(hdr)}")
    print("  " + "─" * (32 + col * len(engine_names)))

    for cat_name, cat_data in all_results.items():
        row = f"  {cat_name:<32}"
        for eng in engine_names:
            eng_data = cat_data.get(eng, {})
            if not eng_data:
                row += f"{'—':<{col}}"
                continue
            # count pass/fail/error across all tests
            total = errors = 0
            for v in eng_data.values():
                if isinstance(v, dict):
                    total += 1
                    if v.get("error"):
                        errors += 1
            passed = total - errors
            pct = round(100 * passed / total) if total else 0
            symbol = ok("✓") if pct >= 80 else (warn("~") if pct >= 50 else bad("✗"))
            row += f"{symbol} {pct}%{'':<{col-8}}"
        print(row)

    print(f"\n{'':=<80}\n")


def main():
    parser = argparse.ArgumentParser(description="LLM Inference Engine Benchmark Suite")
    parser.add_argument("--cat", nargs="+", type=int,
                        help="Run only these category numbers (1-9)")
    parser.add_argument("--list", action="store_true", help="List categories and exit")
    parser.add_argument("--summary-only", action="store_true",
                        help="Skip running; just re-print summary from existing results")
    args = parser.parse_args()

    if args.list:
        print("\nAvailable categories:")
        for num, name, _ in CATEGORIES:
            print(f"  {num}. {name}")
        return

    selected = args.cat or [c[0] for c in CATEGORIES]

    if not args.summary_only:
        header("LLM Inference Engine Benchmark Suite")
        print(f"  Engines: {[cfg.name for cfg in ENGINES if cfg.enabled]}")
        print(f"  Categories: {selected}")
        print(f"  Results dir: {RESULTS_DIR}\n")

        for num, name, module_path in CATEGORIES:
            if num not in selected:
                continue
            print(f"\n{'─'*60}")
            print(f"  Running category {num}: {name}")
            print(f"{'─'*60}")
            try:
                import importlib
                mod = importlib.import_module(module_path)
                mod.run()
            except Exception as e:
                print(f"  {bad('ERROR')} in category {num}: {e}")

    # Print summary
    all_results = load_latest_results(selected)
    if all_results:
        print_summary(all_results)
        save_json("final_summary", {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engines": [cfg.name for cfg in ENGINES if cfg.enabled],
            "categories_run": selected,
            "results": all_results,
        })
    else:
        print("No result files found. Run benchmarks first.")


if __name__ == "__main__":
    main()