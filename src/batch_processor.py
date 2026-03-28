"""
Orchestrates the distributed translation pipeline:
  1. Reads Parquet input files
  2. Splits data across N parallel workers
  3. Each worker translates its chunk independently
  4. Merges results and saves output + performance report

Can also be run directly:
    python -m src.batch_processor [--workers 16] [--huggingface]
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import (
    DATA_DIR,
    OUTPUT_DIR,
    LOG_DIR,
    NUM_WORKERS,
    BATCH_SIZE,
)
from src.cache_manager import TranslationCache
from src.translate_engine import TranslationEngine
from utils.logger import get_logger

logger = get_logger("batch_processor")


def _process_worker(
    worker_id: int,
    texts: list[str],
    target_langs: list[str],
    use_huggingface: bool = False,
) -> dict:
    """
    Worker function that runs in a separate process.
    Gets a slice of the data, translates it, and returns results + stats.
    """
    worker_logger = get_logger(f"worker_{worker_id:02d}")
    worker_logger.info(
        f"Worker {worker_id:02d} started: {len(texts):,} texts"
    )

    start_time = time.time()
    engine = TranslationEngine(
        cache=TranslationCache(),
        use_huggingface=use_huggingface,
    )

    # group by target language so each API call only targets one lang
    lang_groups: dict[str, list[tuple[int, str]]] = {}
    for i, (text, lang) in enumerate(zip(texts, target_langs)):
        lang_groups.setdefault(lang, []).append((i, text))

    results_array = [None] * len(texts)

    for lang, items in lang_groups.items():
        indices, lang_texts = zip(*items)
        lang_texts = list(lang_texts)

        worker_logger.info(f"  Translating {len(lang_texts):,} texts -> {lang}")

        translations = engine.translate_batch(
            texts=lang_texts,
            target_lang=lang,
        )

        for idx, translation in zip(indices, translations):
            results_array[idx] = translation

    elapsed = time.time() - start_time
    stats = engine.get_stats()
    stats["worker_id"] = worker_id
    stats["elapsed_seconds"] = round(elapsed, 2)
    stats["texts_processed"] = len(texts)

    worker_logger.info(
        f"Worker {worker_id:02d} done in {elapsed:.1f}s "
        f"({stats['api_calls_made']} API calls, "
        f"{stats['api_calls_saved']} cached)"
    )

    engine.cache.save_to_disk()

    return {
        "translations": results_array,
        "stats": stats,
    }


class BatchProcessor:
    """Manages the full translation pipeline end to end."""

    def __init__(
        self,
        input_dir: Path = DATA_DIR,
        output_dir: Path = OUTPUT_DIR,
        num_workers: int = NUM_WORKERS,
        use_huggingface: bool = False,
    ):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.num_workers = num_workers
        self.use_huggingface = use_huggingface
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict:
        """
        Execute the pipeline:
        load data -> split into batches -> translate in parallel ->
        merge -> save output -> generate report.
        """
        pipeline_start = time.time()
        logger.info("=" * 60)
        logger.info("Starting distributed translation pipeline")
        logger.info("=" * 60)

        # load input
        df = self._load_input_data()
        if df is None or df.empty:
            logger.error("No input data found. Run data generator first.")
            return {}

        total_chars = df["char_count"].sum()
        logger.info(
            f"Loaded {len(df):,} rows | {total_chars:,} characters | "
            f"{df['target_lang'].nunique()} target languages"
        )

        # estimate how long sequential would take (for comparison)
        sequential_estimate = self._estimate_sequential_time(df)

        # split and process
        batches = self._split_into_batches(df)
        logger.info(f"\nLaunching {self.num_workers} parallel workers...")
        all_translations, all_stats = self._process_parallel(batches)

        # merge results
        df["translated_text"] = all_translations
        df["translation_status"] = df["translated_text"].apply(
            lambda x: "success" if x and x != "" else "failed"
        )

        # save
        output_path = self._save_output(df)

        # report
        pipeline_elapsed = time.time() - pipeline_start
        report = self._generate_report(
            df=df,
            stats_list=all_stats,
            total_time=pipeline_elapsed,
            sequential_estimate=sequential_estimate,
        )

        logger.info("=" * 60)
        logger.info("Pipeline complete")
        logger.info(f"   Time:          {pipeline_elapsed:.1f}s")
        logger.info(f"   Output:        {output_path}")
        logger.info(f"   Rows:          {len(df):,}")
        logger.info(f"   Characters:    {total_chars:,}")
        logger.info("=" * 60)

        return report

    def _load_input_data(self) -> Optional[pd.DataFrame]:
        """Load all parquet files from input dir. Falls back to CSV."""
        parquet_files = list(self.input_dir.glob("source_data_*.parquet"))

        if not parquet_files:
            csv_files = list(self.input_dir.glob("*.csv"))
            if csv_files:
                logger.info(f"Loading {len(csv_files)} CSV file(s)...")
                return pd.concat(
                    [pd.read_csv(f) for f in csv_files], ignore_index=True
                )
            return None

        logger.info(f"Loading {len(parquet_files)} Parquet file(s)...")
        dfs = [pd.read_parquet(f) for f in sorted(parquet_files)]
        return pd.concat(dfs, ignore_index=True)

    def _split_into_batches(
        self, df: pd.DataFrame
    ) -> list[tuple[int, list[str], list[str]]]:
        """Split the dataframe into N roughly equal chunks."""
        import numpy as np

        chunks = np.array_split(df, self.num_workers)
        batches = []

        for i, chunk in enumerate(chunks):
            batches.append((
                i,
                chunk["source_text"].tolist(),
                chunk["target_lang"].tolist(),
            ))
            logger.info(
                f"  Batch {i:02d}: {len(chunk):,} texts, "
                f"{chunk['char_count'].sum():,} chars"
            )

        return batches

    def _process_parallel(
        self, batches: list[tuple[int, list[str], list[str]]]
    ) -> tuple[list[str], list[dict]]:
        """Farm out work to ProcessPoolExecutor and collect results."""
        all_stats = []
        results_by_worker: dict[int, list] = {}

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {}
            for worker_id, texts, target_langs in batches:
                future = executor.submit(
                    _process_worker,
                    worker_id,
                    texts,
                    target_langs,
                    self.use_huggingface,
                )
                futures[future] = worker_id

            for future in as_completed(futures):
                worker_id = futures[future]
                try:
                    result = future.result()
                    results_by_worker[worker_id] = result["translations"]
                    all_stats.append(result["stats"])
                    logger.info(
                        f"  Worker {worker_id:02d} completed "
                        f"({result['stats']['elapsed_seconds']:.1f}s)"
                    )
                except Exception as e:
                    logger.error(f"  Worker {worker_id:02d} failed: {e}")
                    batch_size = len(batches[worker_id][1])
                    results_by_worker[worker_id] = [""] * batch_size
                    all_stats.append({"worker_id": worker_id, "error": str(e)})

        # reassemble in worker order
        all_translations = []
        for worker_id in sorted(results_by_worker.keys()):
            all_translations.extend(results_by_worker[worker_id])

        return all_translations, all_stats

    def _save_output(self, df: pd.DataFrame) -> Path:
        """Save translated data as a snappy-compressed parquet file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f"translated_output_{timestamp}.parquet"

        table = pa.Table.from_pandas(df)
        pq.write_table(table, output_path, compression="snappy")

        logger.info(f"Output saved to {output_path}")
        return output_path

    def _estimate_sequential_time(self, df: pd.DataFrame) -> float:
        """Rough estimate of how long single-threaded processing would take,
        based on ~300ms per API call + rate limit sleep."""
        total_texts = len(df)
        estimated_calls = total_texts / BATCH_SIZE
        time_per_call = 0.3 + RATE_LIMIT_SLEEP_SEC
        sequential_time = estimated_calls * time_per_call

        logger.info(
            f"Sequential estimate: {sequential_time:.0f}s "
            f"({estimated_calls:.0f} API calls without caching)"
        )
        return sequential_time

    def _generate_report(
        self,
        df: pd.DataFrame,
        stats_list: list[dict],
        total_time: float,
        sequential_estimate: float,
    ) -> dict:
        """Build and save a JSON performance report."""
        total_api_calls = sum(s.get("api_calls_made", 0) for s in stats_list)
        total_saved = sum(s.get("api_calls_saved", 0) for s in stats_list)
        total_chars = df["char_count"].sum()
        total_errors = sum(s.get("errors", 0) for s in stats_list)
        success_count = (df["translation_status"] == "success").sum()

        speedup = sequential_estimate / total_time if total_time > 0 else 0
        api_reduction = (
            total_saved / (total_api_calls + total_saved) * 100
            if (total_api_calls + total_saved) > 0
            else 0
        )

        report = {
            "pipeline_summary": {
                "timestamp": datetime.now().isoformat(),
                "total_rows": len(df),
                "total_characters": int(total_chars),
                "unique_texts": int(df["source_text"].nunique()),
                "target_languages": df["target_lang"].nunique(),
                "workers_used": self.num_workers,
            },
            "performance": {
                "total_time_seconds": round(total_time, 2),
                "sequential_estimate_seconds": round(sequential_estimate, 2),
                "speedup_factor": round(speedup, 2),
                "time_saved_seconds": round(sequential_estimate - total_time, 2),
            },
            "api_efficiency": {
                "total_api_calls_made": total_api_calls,
                "api_calls_saved_by_cache": total_saved,
                "api_load_reduction_pct": round(api_reduction, 2),
                "total_chars_sent_to_api": sum(
                    s.get("total_chars_sent_to_api", 0) for s in stats_list
                ),
            },
            "quality": {
                "successful_translations": int(success_count),
                "failed_translations": int(len(df) - success_count),
                "error_rate_pct": round(
                    (len(df) - success_count) / len(df) * 100, 4
                ),
                "total_errors": total_errors,
            },
            "worker_stats": stats_list,
        }

        # save as JSON
        report_path = LOG_DIR / f"performance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Performance report: {report_path}")

        # print a quick summary table
        logger.info("\n" + "-" * 50)
        logger.info("Performance comparison:")
        logger.info("-" * 50)
        logger.info(f"  {'Metric':<35} {'Value':>12}")
        logger.info(f"  {'-' * 35} {'-' * 12}")
        logger.info(f"  {'Total Characters':<35} {total_chars:>12,}")
        logger.info(f"  {'Sequential (estimated)':<35} {sequential_estimate:>10.1f}s")
        logger.info(f"  {'Parallel (16 workers)':<35} {total_time:>10.1f}s")
        logger.info(f"  {'Speedup':<35} {speedup:>11.1f}x")
        logger.info(f"  {'API Calls Made':<35} {total_api_calls:>12,}")
        logger.info(f"  {'API Calls Saved (cache)':<35} {total_saved:>12,}")
        logger.info(f"  {'API Reduction':<35} {api_reduction:>10.1f}%")
        logger.info(f"  {'Errors':<35} {total_errors:>12}")
        logger.info("-" * 50)

        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the distributed translation pipeline"
    )
    parser.add_argument(
        "--workers", type=int, default=NUM_WORKERS,
        help=f"Number of parallel workers (default: {NUM_WORKERS})",
    )
    parser.add_argument(
        "--input-dir", type=str, default=str(DATA_DIR),
        help="Input directory with Parquet/CSV files",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(OUTPUT_DIR),
        help="Output directory for translated files",
    )
    parser.add_argument(
        "--huggingface", action="store_true",
        help="Use HuggingFace instead of DeepL",
    )
    args = parser.parse_args()

    processor = BatchProcessor(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        num_workers=args.workers,
        use_huggingface=args.huggingface,
    )

    report = processor.run()

    if report:
        print("\nTranslation pipeline finished.")
        print("Check output/ for translated files, logs/ for reports.")
