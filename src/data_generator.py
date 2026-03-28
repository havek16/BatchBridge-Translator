"""
Generates realistic sample datasets for testing the translation pipeline.

Creates Parquet files with English text, region metadata, and timestamps
that simulate an international product rollout.

Usage:
    python -m src.data_generator --rows 20000 --files 4
"""

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import DATA_DIR, REGIONS, SAMPLE_TARGET_LANGUAGES
from utils.logger import get_logger

logger = get_logger("data_generator")

# Realistic sample texts - product strings, UI labels, notifications, etc.
SAMPLE_TEXTS = [
    "Welcome to our platform! We're glad to have you here.",
    "Your order has been successfully placed and is being processed.",
    "Please verify your email address to complete registration.",
    "This item is currently out of stock. We'll notify you when it's available.",
    "Your subscription has been renewed for another year. Thank you!",
    "Click here to download your invoice for this month's charges.",
    "We've updated our privacy policy. Please review the changes.",
    "Congratulations! You've earned a reward. Check your account for details.",
    "Scheduled maintenance will occur on Sunday from 2 AM to 6 AM UTC.",
    "Your password has been changed successfully. If you didn't make this change, contact support immediately.",
    "Thank you for your feedback! It helps us improve our service.",
    "New features are now available in your dashboard. Explore what's new!",
    "Your shipping address has been updated. Next orders will use this address.",
    "This product has a 30-day money-back guarantee. No questions asked.",
    "You have 3 unread messages in your inbox. Click to view them.",
    "Our customer support team is available 24/7. How can we help you today?",
    "Your account security score is 85%. Enable two-factor authentication to reach 100%.",
    "Flash sale! Get 40% off on selected items. Offer valid until midnight.",
    "Your recent search results have been saved. Access them from your profile.",
    "We detected a login from a new device. Was this you?",
    "Complete your profile to unlock personalized recommendations.",
    "Your trial period ends in 5 days. Upgrade now to keep all features.",
    "Rate your recent purchase to help other customers make informed decisions.",
    "Your referral code has been applied. You'll receive credit on your next order.",
    "Server response time has improved by 35% since our last update.",
    "Data export is ready for download. The file will be available for 48 hours.",
    "Your payment method has been declined. Please update your billing information.",
    "We noticed unusual activity on your account. Please verify your identity.",
    "Seasonal collection is now live! Browse the latest arrivals.",
    "Your loyalty points balance is 2,450 points. Redeem them for exclusive rewards.",
    "System update required: Please restart the application to apply changes.",
    "Two-step verification has been enabled for your account. Your account is now more secure.",
    "New comment on your post: 'Great insights! Thanks for sharing.'",
    "Your document has been shared with 3 collaborators. They can now view and edit.",
    "Weekly report: You've completed 12 tasks and logged 38 hours this week.",
    "Reminder: Your appointment is scheduled for tomorrow at 10 AM. Don't forget!",
    "Your cart has items waiting! Complete your purchase before they sell out.",
    "API rate limit reached. Please wait 60 seconds before making another request.",
    "Backup completed successfully. All your data has been securely stored.",
    "Version 3.2.1 release notes: Bug fixes, performance improvements, and new analytics dashboard.",
]

# Duplicate some texts to simulate real data redundancy.
# About 40% of rows end up as duplicates, which is what makes
# the caching so effective.
SAMPLE_TEXTS_WEIGHTED = SAMPLE_TEXTS * 3 + SAMPLE_TEXTS[:15] * 5


def generate_sample_data(
    num_rows: int = 20_000,
    num_files: int = 4,
    output_dir: Path = DATA_DIR,
) -> list[Path]:
    """Generate sample Parquet files for the translation pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_per_file = num_rows // num_files
    generated_files = []

    region_keys = list(REGIONS.keys())
    base_date = datetime(2024, 1, 1)

    logger.info(f"Generating {num_rows:,} rows across {num_files} files...")

    for file_idx in range(num_files):
        rows = []
        for i in range(rows_per_file):
            region = random.choice(region_keys)
            region_info = REGIONS[region]
            target_lang = random.choice(region_info["languages"])

            # spread dates across ~6 months
            date_offset = random.randint(0, 180)
            timestamp = base_date + timedelta(
                days=date_offset,
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )

            text = random.choice(SAMPLE_TEXTS_WEIGHTED)

            rows.append(
                {
                    "id": f"msg_{file_idx}_{i:06d}",
                    "source_text": text,
                    "source_lang": "EN",
                    "target_lang": target_lang,
                    "region": region,
                    "region_name": region_info["name"],
                    "category": random.choice(
                        ["notification", "email", "ui_label", "documentation", "marketing"]
                    ),
                    "priority": random.choice(["high", "medium", "low"]),
                    "timestamp": timestamp.isoformat(),
                    "char_count": len(text),
                }
            )

        df = pd.DataFrame(rows)

        file_path = output_dir / f"source_data_part_{file_idx:02d}.parquet"
        table = pa.Table.from_pandas(df)
        pq.write_table(table, file_path, compression="snappy")

        generated_files.append(file_path)
        logger.info(
            f"  {file_path.name}: {len(df):,} rows, "
            f"{df['char_count'].sum():,} characters"
        )

    total_chars = sum(
        pd.read_parquet(f)["char_count"].sum() for f in generated_files
    )
    logger.info(
        f"Done: {num_rows:,} rows, "
        f"{total_chars:,} total chars across {num_files} files"
    )

    return generated_files


def generate_rollout_analytics_data(output_dir: Path = DATA_DIR) -> Path:
    """
    Generate fake international rollout analytics data.

    Includes one deliberately 'broken' region (MEA with FR) that has
    very high failure rates -- this is intentional so the dashboard
    can demonstrate anomaly detection.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    base_date = datetime(2024, 1, 1)

    for day_offset in range(90):
        date = base_date + timedelta(days=day_offset)
        for region, info in REGIONS.items():
            for lang in info["languages"]:
                total_requests = random.randint(500, 5000)

                if region == "MEA" and lang == "FR":
                    # deliberately misconfigured: very low success, high latency
                    success_rate = random.uniform(0.02, 0.15)
                    avg_latency_ms = random.uniform(3000, 8000)
                elif region == "APAC" and lang == "KO":
                    # slightly degraded
                    success_rate = random.uniform(0.75, 0.90)
                    avg_latency_ms = random.uniform(800, 2000)
                else:
                    # normal/healthy
                    success_rate = random.uniform(0.95, 0.999)
                    avg_latency_ms = random.uniform(100, 500)

                error_rate = 1.0 - success_rate

                rows.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "region": region,
                        "region_name": info["name"],
                        "target_language": lang,
                        "total_requests": total_requests,
                        "successful_translations": int(total_requests * success_rate),
                        "failed_translations": int(total_requests * error_rate),
                        "success_rate": round(success_rate * 100, 2),
                        "avg_latency_ms": round(avg_latency_ms, 1),
                        "api_calls_made": int(total_requests * 0.13),
                        "api_calls_saved": int(total_requests * 0.87),
                        "characters_processed": total_requests * random.randint(50, 200),
                    }
                )

    df = pd.DataFrame(rows)
    file_path = output_dir / "rollout_analytics.parquet"
    table = pa.Table.from_pandas(df)
    pq.write_table(table, file_path, compression="snappy")

    logger.info(f"Rollout analytics: {len(df):,} records -> {file_path.name}")
    return file_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate sample data for the translation system"
    )
    parser.add_argument(
        "--rows", type=int, default=20_000, help="Total rows to generate"
    )
    parser.add_argument(
        "--files", type=int, default=4, help="Number of Parquet files"
    )
    args = parser.parse_args()

    generate_sample_data(num_rows=args.rows, num_files=args.files)
    generate_rollout_analytics_data()
    print("\nSample data generated. Check data/sample/")
