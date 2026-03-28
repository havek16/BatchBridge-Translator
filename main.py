"""
main.py
========
CLI entry point for the translation pipeline.

Usage:
    python main.py generate --rows 20000
    python main.py translate --workers 16
    python main.py dashboard
    python main.py all
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def cmd_generate(args):
    """Generate sample data for testing the pipeline."""
    from src.data_generator import generate_sample_data, generate_rollout_analytics_data

    print("=" * 60)
    print("Generating sample data...")
    print("=" * 60)

    generate_sample_data(num_rows=args.rows, num_files=args.files)
    generate_rollout_analytics_data()

    print("\nDone. Sample data saved to data/sample/")


def cmd_translate(args):
    """Run the translation pipeline."""
    from src.batch_processor import BatchProcessor

    print("=" * 60)
    print("Starting translation pipeline...")
    print("=" * 60)

    processor = BatchProcessor(
        num_workers=args.workers,
        use_huggingface=args.huggingface,
    )
    report = processor.run()

    if report:
        perf = report.get("performance", {})
        api = report.get("api_efficiency", {})
        print("\n" + "=" * 60)
        print("Results:")
        print("=" * 60)
        print(f"  Total time:        {perf.get('total_time_seconds', 0):.1f}s")
        print(f"  Speedup:           {perf.get('speedup_factor', 0):.1f}x faster")
        print(f"  API reduction:     {api.get('api_load_reduction_pct', 0):.0f}%")
        print(f"  Errors:            {report.get('quality', {}).get('total_errors', 0)}")
        print("=" * 60)


def cmd_dashboard(args):
    """Launch the Streamlit dashboard."""
    print("=" * 60)
    print("Starting dashboard at http://localhost:8501")
    print("Press Ctrl+C to stop.")
    print("=" * 60 + "\n")

    dashboard_path = PROJECT_ROOT / "dashboard" / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(dashboard_path),
         "--server.port", str(args.port)],
        cwd=str(PROJECT_ROOT),
    )


def cmd_all(args):
    """Run the full pipeline: generate -> translate -> dashboard."""
    cmd_generate(args)
    print()
    cmd_translate(args)
    print()
    cmd_dashboard(args)


def main():
    parser = argparse.ArgumentParser(
        description="Distributed Translation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py generate --rows 20000
  python main.py translate --workers 16
  python main.py translate --huggingface
  python main.py dashboard
  python main.py all
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # generate
    gen_parser = subparsers.add_parser("generate", help="Generate sample data")
    gen_parser.add_argument("--rows", type=int, default=20_000, help="Number of rows")
    gen_parser.add_argument("--files", type=int, default=4, help="Number of Parquet files")

    # translate
    trans_parser = subparsers.add_parser("translate", help="Run translation pipeline")
    trans_parser.add_argument("--workers", type=int, default=16, help="Parallel workers")
    trans_parser.add_argument("--huggingface", action="store_true",
                              help="Use HuggingFace API (free, no key needed)")

    # dashboard
    dash_parser = subparsers.add_parser("dashboard", help="Launch Streamlit dashboard")
    dash_parser.add_argument("--port", type=int, default=8501, help="Dashboard port")

    # all (full pipeline)
    all_parser = subparsers.add_parser("all", help="Generate + Translate + Dashboard")
    all_parser.add_argument("--rows", type=int, default=20_000)
    all_parser.add_argument("--files", type=int, default=4)
    all_parser.add_argument("--workers", type=int, default=16)
    all_parser.add_argument("--huggingface", action="store_true")
    all_parser.add_argument("--port", type=int, default=8501)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        "generate": cmd_generate,
        "translate": cmd_translate,
        "dashboard": cmd_dashboard,
        "all": cmd_all,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
