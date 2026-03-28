# Distributed Translation System

A high-performance translation pipeline using Python multiprocessing, Parquet batching, and the DeepL API. Processes large datasets in parallel across 16 workers with smart caching to cut API usage by ~87%.

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## What it does

- Splits translation workload across 16 parallel workers using `ProcessPoolExecutor`
- Batches 50 texts per API call instead of one-by-one, reducing total API calls by ~87%
- SHA-256 dedup cache so identical texts are only translated once
- Exponential backoff + retry logic for rate limiting and transient failures
- Streamlit dashboard with rollout analytics, anomaly detection, and downloadable reports

## Architecture

```
Input (Parquet/CSV)
    |
    v
Data Loader --> Batch Splitter (16 chunks)
    |
    +---> Worker 01 --+
    +---> Worker 02 --+---> Translation Cache (SHA-256 dedup)
    +---> ...      ---+         |
    +---> Worker 16 --+    Cache miss? --> DeepL API (batch 50/call)
                                           + Retry + Backoff
    |
    v
Output (Translated Parquet + JSON report)
    |
    v
Streamlit Dashboard (metrics, heatmaps, anomaly detection)
```

## Project structure

```
distributed-translation-system/
├── main.py                 # CLI entry point
├── requirements.txt
├── .env.example            # env var template
├── .gitignore
├── LICENSE
│
├── src/
│   ├── config.py           # centralized config
│   ├── translate_engine.py # DeepL + HuggingFace fallback
│   ├── batch_processor.py  # parallel orchestrator
│   ├── cache_manager.py    # SHA-256 disk-backed cache
│   └── data_generator.py   # sample data generator
│
├── dashboard/
│   └── app.py              # Streamlit dashboard (4 pages)
│
├── utils/
│   └── logger.py           # structured logging
│
├── data/sample/            # generated input data
├── output/                 # translated output
├── logs/                   # pipeline logs + reports
└── notebooks/              # analysis notebooks
```

## Getting started

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
git clone https://github.com/yashn/distributed-translation-system.git
cd distributed-translation-system

python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows

pip install -r requirements.txt
```

### DeepL API key (free)

1. Sign up at [deepl.com/pro-api](https://www.deepl.com/pro-api) (free tier, no credit card)
2. Copy your API key
3. Create `.env` from the template:

```bash
cp .env.example .env
# edit .env and add your key
```

> Free tier gives 500k characters/month, which is plenty for this project.

> **No DeepL key?** Use the HuggingFace fallback (no key needed):
> ```bash
> python main.py translate --huggingface
> ```

### Run it

```bash
# 1. generate sample data
python main.py generate --rows 20000

# 2. translate
python main.py translate --workers 16

# 3. launch dashboard
python main.py dashboard
```

Or run everything at once:

```bash
python main.py all
```

Dashboard opens at http://localhost:8501

## Performance

| Metric | Sequential | Parallel (16 workers) | Improvement |
|---|---|---|---|
| Processing time | ~612s | ~45s | 13.5x faster |
| API calls (no cache) | ~400 | ~400 | — |
| API calls (with cache) | — | ~52 | 87% reduction |
| Characters processed | 1.84M | 1.84M | Same output |
| Errors | Varies | 0 | Zero errors |

## Dashboard

The Streamlit dashboard has 4 pages:

1. **Pipeline Metrics** — Characters processed, speedup comparison, API optimization donut chart
2. **Rollout Analytics** — Heatmap of success rates by region/language, anomaly detection, failure bar charts, time series with SLA line
3. **24h Impact Dashboard** — Incident timeline, before/after comparison, recovery curve
4. **Downloads** — Export translated CSV, JSON report, markdown summary

## Configuration

Settings via `.env` or `src/config.py`:

| Variable | Default | Description |
|---|---|---|
| `DEEPL_API_KEY` | (required) | DeepL Free API key |
| `NUM_WORKERS` | `16` | Parallel workers |
| `BATCH_SIZE` | `50` | Texts per API call |
| `MAX_RETRIES` | `5` | Retry attempts |
| `RATE_LIMIT_SLEEP_SEC` | `1.5` | Sleep between API calls |

## License

MIT — see [LICENSE](LICENSE).
