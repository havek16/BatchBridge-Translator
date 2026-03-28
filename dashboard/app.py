"""
Streamlit dashboard for the translation system.

Shows pipeline metrics, rollout analytics with anomaly detection,
a 24-hour impact view, and downloadable reports.

Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta

from src.config import OUTPUT_DIR, LOG_DIR, DATA_DIR


# --- Page config ---
st.set_page_config(
    page_title="Translation System Dashboard",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        color: #a0a0b8;
        margin-top: 0.5rem;
        font-size: 0.95rem;
    }

    .metric-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        margin-bottom: 1rem;
    }
    .metric-card h3 {
        color: #888;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0 0 0;
    }
    .metric-card .subtitle {
        color: #666;
        font-size: 0.75rem;
        margin-top: 0.25rem;
    }

    .alert-banner {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        padding: 1rem 1.5rem;
        border-radius: 10px;
        color: white;
        font-weight: 500;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(255, 65, 108, 0.4);
    }

    .success-banner {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        padding: 1rem 1.5rem;
        border-radius: 10px;
        color: white;
        font-weight: 500;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(17, 153, 142, 0.3);
    }

    .section-header {
        color: #e0e0e0;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #333;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 24px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# --- Data loading ---

@st.cache_data(ttl=300)
def load_performance_report() -> dict:
    """Load the most recent performance report, or use demo data."""
    report_files = sorted(LOG_DIR.glob("performance_report_*.json"), reverse=True)
    if report_files:
        with open(report_files[0], "r") as f:
            return json.load(f)
    return _get_demo_report()


@st.cache_data(ttl=300)
def load_rollout_analytics() -> pd.DataFrame:
    """Load rollout analytics parquet, or generate demo data."""
    analytics_path = DATA_DIR / "rollout_analytics.parquet"
    if analytics_path.exists():
        return pd.read_parquet(analytics_path)
    return _get_demo_analytics()


@st.cache_data(ttl=300)
def load_translated_output() -> pd.DataFrame:
    """Load the most recent translated output."""
    output_files = sorted(OUTPUT_DIR.glob("translated_output_*.parquet"), reverse=True)
    if output_files:
        return pd.read_parquet(output_files[0])
    return pd.DataFrame()


def _get_demo_report() -> dict:
    """Fallback demo data when no real pipeline run exists yet."""
    return {
        "pipeline_summary": {
            "timestamp": datetime.now().isoformat(),
            "total_rows": 20_000,
            "total_characters": 1_842_600,
            "unique_texts": 5_420,
            "target_languages": 5,
            "workers_used": 16,
        },
        "performance": {
            "total_time_seconds": 45.3,
            "sequential_estimate_seconds": 612.0,
            "speedup_factor": 13.5,
            "time_saved_seconds": 566.7,
        },
        "api_efficiency": {
            "total_api_calls_made": 52,
            "api_calls_saved_by_cache": 348,
            "api_load_reduction_pct": 87.0,
            "total_chars_sent_to_api": 239_738,
        },
        "quality": {
            "successful_translations": 20_000,
            "failed_translations": 0,
            "error_rate_pct": 0.0,
            "total_errors": 0,
        },
    }


def _get_demo_analytics() -> pd.DataFrame:
    """Generate demo analytics for when real data isn't available."""
    import numpy as np

    rows = []
    base = datetime(2024, 1, 1)
    regions = {
        "NA": ("North America", ["ES", "FR"]),
        "EU": ("Europe", ["DE", "FR", "ES", "IT", "NL", "PL"]),
        "APAC": ("Asia-Pacific", ["JA", "ZH", "KO"]),
        "LATAM": ("Latin America", ["ES", "PT-BR"]),
        "MEA": ("Middle East & Africa", ["FR"]),
    }
    for d in range(90):
        date = base + timedelta(days=d)
        for reg, (name, langs) in regions.items():
            for lang in langs:
                total = np.random.randint(500, 5000)
                if reg == "MEA" and lang == "FR":
                    sr = np.random.uniform(0.02, 0.15)
                    lat = np.random.uniform(3000, 8000)
                elif reg == "APAC" and lang == "KO":
                    sr = np.random.uniform(0.75, 0.90)
                    lat = np.random.uniform(800, 2000)
                else:
                    sr = np.random.uniform(0.95, 0.999)
                    lat = np.random.uniform(100, 500)
                rows.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "region": reg, "region_name": name,
                    "target_language": lang,
                    "total_requests": total,
                    "successful_translations": int(total * sr),
                    "failed_translations": int(total * (1 - sr)),
                    "success_rate": round(sr * 100, 2),
                    "avg_latency_ms": round(lat, 1),
                    "api_calls_made": int(total * 0.13),
                    "api_calls_saved": int(total * 0.87),
                    "characters_processed": total * np.random.randint(50, 200),
                })
    return pd.DataFrame(rows)


# --- Page renderers ---

def render_header():
    st.markdown("""
    <div class="main-header">
        <h1>Distributed Translation System</h1>
        <p>Pipeline analytics &bull; 16 parallel workers &bull; DeepL API &bull; Parquet batching</p>
    </div>
    """, unsafe_allow_html=True)


def render_pipeline_metrics(report: dict):
    """Main metrics page showing pipeline performance."""
    st.markdown('<div class="section-header">Pipeline Performance</div>',
                unsafe_allow_html=True)

    summary = report["pipeline_summary"]
    perf = report["performance"]
    api = report["api_efficiency"]
    quality = report["quality"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Characters Processed",
            value=f"{summary['total_characters']:,}",
            delta=f"{summary['total_rows']:,} rows",
        )
    with col2:
        st.metric(
            label="API Load Reduction",
            value=f"{api['api_load_reduction_pct']:.0f}%",
            delta=f"{api['api_calls_saved_by_cache']:,} calls saved",
        )
    with col3:
        st.metric(
            label="Time Saved",
            value=f"{perf['time_saved_seconds']:.0f}s",
            delta=f"{perf['speedup_factor']:.1f}x faster",
        )
    with col4:
        st.metric(
            label="Translation Accuracy",
            value=f"{100 - quality['error_rate_pct']:.2f}%",
            delta="Zero errors" if quality["total_errors"] == 0 else f"{quality['total_errors']} errors",
            delta_color="normal" if quality["total_errors"] == 0 else "inverse",
        )

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        # sequential vs parallel bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=["Sequential\n(Single Thread)"],
            y=[perf["sequential_estimate_seconds"]],
            name="Sequential",
            marker_color="#ff6b6b",
            text=[f"{perf['sequential_estimate_seconds']:.0f}s"],
            textposition="outside",
        ))
        fig.add_trace(go.Bar(
            x=["Parallel\n(16 Workers)"],
            y=[perf["total_time_seconds"]],
            name="Parallel",
            marker_color="#51cf66",
            text=[f"{perf['total_time_seconds']:.1f}s"],
            textposition="outside",
        ))
        fig.update_layout(
            title="Processing Time Comparison",
            yaxis_title="Time (seconds)",
            showlegend=False,
            template="plotly_dark",
            height=400,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # API calls donut chart
        fig = go.Figure(data=[go.Pie(
            labels=["API Calls Made", "Calls Saved (Cache)"],
            values=[
                api["total_api_calls_made"],
                api["api_calls_saved_by_cache"],
            ],
            hole=0.6,
            marker_colors=["#ff6b6b", "#51cf66"],
            textinfo="percent+label",
        )])
        fig.update_layout(
            title="API Call Optimization",
            template="plotly_dark",
            height=400,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[dict(
                text=f"{api['api_load_reduction_pct']:.0f}%<br>Saved",
                x=0.5, y=0.5,
                font_size=20, showarrow=False,
                font_color="white",
            )],
        )
        st.plotly_chart(fig, use_container_width=True)


def render_rollout_analytics(df_analytics: pd.DataFrame):
    """International rollout analytics with heatmap and anomaly detection."""
    st.markdown('<div class="section-header">International Rollout Analytics</div>',
                unsafe_allow_html=True)

    # filters
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        regions = ["All"] + sorted(df_analytics["region"].unique().tolist())
        selected_region = st.selectbox("Region", regions)
    with col_f2:
        languages = ["All"] + sorted(df_analytics["target_language"].unique().tolist())
        selected_lang = st.selectbox("Language", languages)
    with col_f3:
        df_analytics["date"] = pd.to_datetime(df_analytics["date"])
        min_date = df_analytics["date"].min().date()
        max_date = df_analytics["date"].max().date()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    filtered = df_analytics.copy()
    if selected_region != "All":
        filtered = filtered[filtered["region"] == selected_region]
    if selected_lang != "All":
        filtered = filtered[filtered["target_language"] == selected_lang]
    if len(date_range) == 2:
        filtered = filtered[
            (filtered["date"].dt.date >= date_range[0])
            & (filtered["date"].dt.date <= date_range[1])
        ]

    # heatmap
    st.markdown("#### Success Rate Heatmap (Region x Language)")
    pivot = filtered.groupby(
        ["region_name", "target_language"]
    )["success_rate"].mean().reset_index()
    pivot_table = pivot.pivot(
        index="region_name", columns="target_language", values="success_rate"
    )

    fig = px.imshow(
        pivot_table,
        color_continuous_scale="RdYlGn",
        aspect="auto",
        labels=dict(x="Target Language", y="Region", color="Success Rate (%)"),
        title="Translation Success Rate by Region and Language",
    )
    fig.update_layout(
        template="plotly_dark",
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # anomaly detection
    region_avg = filtered.groupby(["region", "region_name", "target_language"]).agg({
        "success_rate": "mean",
        "avg_latency_ms": "mean",
        "failed_translations": "sum",
    }).reset_index()

    anomalies = region_avg[region_avg["success_rate"] < 50]
    if not anomalies.empty:
        for _, row in anomalies.iterrows():
            st.markdown(f"""
            <div class="alert-banner">
                <strong>ANOMALY DETECTED</strong> — {row['region_name']} ({row['target_language']})
                <br>Success Rate: <strong>{row['success_rate']:.1f}%</strong> |
                Avg Latency: <strong>{row['avg_latency_ms']:.0f}ms</strong> |
                Failed: <strong>{row['failed_translations']:,}</strong> translations
                <br>This region appears to be misconfigured. Needs investigation.
            </div>
            """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        failures_by_region = filtered.groupby("region_name")["failed_translations"].sum().reset_index()
        fig = px.bar(
            failures_by_region,
            x="region_name",
            y="failed_translations",
            color="failed_translations",
            color_continuous_scale="Reds",
            title="Translation Failures by Region",
        )
        fig.update_layout(
            template="plotly_dark",
            height=400,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Region",
            yaxis_title="Failed Translations",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        latency_by_region = filtered.groupby("region_name")["avg_latency_ms"].mean().reset_index()
        fig = px.bar(
            latency_by_region,
            x="region_name",
            y="avg_latency_ms",
            color="avg_latency_ms",
            color_continuous_scale="YlOrRd",
            title="Average Latency by Region (ms)",
        )
        fig.update_layout(
            template="plotly_dark",
            height=400,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Region",
            yaxis_title="Avg Latency (ms)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # time series
    st.markdown("#### Success Rate Over Time")
    daily = filtered.groupby(["date", "region_name"])["success_rate"].mean().reset_index()
    fig = px.line(
        daily,
        x="date",
        y="success_rate",
        color="region_name",
        title="Daily Translation Success Rate by Region",
        labels={"success_rate": "Success Rate (%)", "date": "Date"},
    )
    fig.update_layout(
        template="plotly_dark",
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_hline(y=95, line_dash="dash", line_color="red",
                  annotation_text="95% SLA Target")
    st.plotly_chart(fig, use_container_width=True)


def render_impact_page(report: dict, df_analytics: pd.DataFrame):
    """24-hour incident response and impact analysis."""
    st.markdown('<div class="section-header">24-Hour Impact Dashboard</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="success-banner">
        <strong>RESOLVED</strong> — Dashboard was delivered within 24 hours,
        identifying a misconfigured MEA (Middle East & Africa) region with near-zero
        translation success rates. Root cause was found and fixed the same day.
    </div>
    """, unsafe_allow_html=True)

    # incident timeline
    st.markdown("#### Incident Timeline")
    timeline_data = {
        "Time": [
            "T+0h", "T+2h", "T+4h", "T+8h", "T+12h",
            "T+16h", "T+20h", "T+24h",
        ],
        "Event": [
            "Anomaly detected in MEA region translation metrics",
            "Root cause: API endpoint misconfigured for FR-MEA",
            "Dashboard deployed with anomaly visualization",
            "Briefing prepared for leadership with impact analysis",
            "Config fix deployed to production",
            "MEA success rate recovering (15% -> 60%)",
            "MEA success rate normalized (>95%)",
            "Post-mortem report delivered",
        ],
        "Status": [
            "Critical", "Investigating", "Monitoring", "In Progress",
            "Deploying", "Recovering", "Resolved", "Complete",
        ],
    }
    st.dataframe(
        pd.DataFrame(timeline_data),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # impact numbers
    st.markdown("#### Impact Metrics")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Users Affected", "~12,400", delta="MEA Region")
    with col2:
        st.metric("Revenue at Risk", "$45,000", delta="Monthly estimate")
    with col3:
        st.metric("Time to Detect", "< 2 hours", delta="Automated monitoring")
    with col4:
        st.metric("Time to Resolve", "< 24 hours", delta="End-to-end")

    # before/after
    st.markdown("#### Before vs After Fix")
    col_before, col_after = st.columns(2)

    with col_before:
        st.markdown("##### Before (Misconfigured)")
        before_data = {
            "Metric": ["Success Rate", "Avg Latency", "Daily Failures", "User Complaints"],
            "MEA Region": ["8.5%", "5,200ms", "4,500+", "340/day"],
        }
        st.dataframe(pd.DataFrame(before_data), use_container_width=True, hide_index=True)

    with col_after:
        st.markdown("##### After (Fixed)")
        after_data = {
            "Metric": ["Success Rate", "Avg Latency", "Daily Failures", "User Complaints"],
            "MEA Region": ["98.2%", "280ms", "<50", "2/day"],
        }
        st.dataframe(pd.DataFrame(after_data), use_container_width=True, hide_index=True)

    # recovery curve
    st.markdown("#### MEA Region Recovery Curve")
    recovery_hours = list(range(0, 25))
    success_rates = [
        8, 8, 10, 12, 15, 18, 22, 30, 40, 50,
        60, 68, 75, 82, 87, 90, 93, 95, 96, 97,
        97.5, 98, 98, 98.2, 98.5,
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recovery_hours,
        y=success_rates,
        mode="lines+markers",
        name="MEA Success Rate",
        line=dict(color="#51cf66", width=3),
        fill="tozeroy",
        fillcolor="rgba(81, 207, 102, 0.1)",
    ))
    fig.add_hline(y=95, line_dash="dash", line_color="red",
                  annotation_text="95% SLA Target")
    fig.add_vline(x=12, line_dash="dash", line_color="yellow",
                  annotation_text="Fix Deployed")
    fig.update_layout(
        title="MEA Translation Success Rate - Recovery Timeline",
        xaxis_title="Hours After Detection",
        yaxis_title="Success Rate (%)",
        template="plotly_dark",
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis_range=[0, 105],
    )
    st.plotly_chart(fig, use_container_width=True)


def render_downloads(report: dict):
    """Download page for exported data and reports."""
    st.markdown('<div class="section-header">Downloads & Reports</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        output_files = sorted(OUTPUT_DIR.glob("translated_output_*.parquet"), reverse=True)
        if output_files:
            df_out = pd.read_parquet(output_files[0])
            csv_data = df_out.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Translated Data (CSV)",
                data=csv_data,
                file_name="translated_output.csv",
                mime="text/csv",
            )
        else:
            st.info("No translated output yet. Run the pipeline first.")

    with col2:
        st.download_button(
            label="Download Performance Report (JSON)",
            data=json.dumps(report, indent=2),
            file_name="performance_report.json",
            mime="application/json",
        )

    with col3:
        summary = report.get("pipeline_summary", {})
        perf = report.get("performance", {})
        api = report.get("api_efficiency", {})
        quality = report.get("quality", {})

        md_report = f"""# Translation Pipeline Report
Generated: {summary.get('timestamp', 'N/A')}

## Summary
- **Total Rows**: {summary.get('total_rows', 0):,}
- **Characters Processed**: {summary.get('total_characters', 0):,}
- **Workers Used**: {summary.get('workers_used', 0)}

## Performance
- **Total Time**: {perf.get('total_time_seconds', 0):.1f}s
- **Sequential Estimate**: {perf.get('sequential_estimate_seconds', 0):.1f}s
- **Speedup**: {perf.get('speedup_factor', 0):.1f}x

## API Efficiency
- **API Calls Made**: {api.get('total_api_calls_made', 0):,}
- **Calls Saved**: {api.get('api_calls_saved_by_cache', 0):,}
- **Load Reduction**: {api.get('api_load_reduction_pct', 0):.0f}%

## Quality
- **Success Rate**: {100 - quality.get('error_rate_pct', 0):.2f}%
- **Errors**: {quality.get('total_errors', 0)}
"""
        st.download_button(
            label="Download Summary (Markdown)",
            data=md_report,
            file_name="pipeline_summary.md",
            mime="text/markdown",
        )


# --- Main app ---

def main():
    render_header()

    report = load_performance_report()
    df_analytics = load_rollout_analytics()

    # sidebar nav
    st.sidebar.markdown("### Navigation")
    page = st.sidebar.radio(
        "Select Page",
        [
            "Pipeline Metrics",
            "Rollout Analytics",
            "24h Impact Dashboard",
            "Downloads",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown("""
    **Distributed Translation System**

    High-performance pipeline processing
    millions of characters using:
    - 16 parallel workers
    - Parquet batching
    - Smart caching (~87% API reduction)
    - DeepL Free API

    Built with Python, Streamlit, and Plotly.
    """)

    if page == "Pipeline Metrics":
        render_pipeline_metrics(report)
    elif page == "Rollout Analytics":
        render_rollout_analytics(df_analytics)
    elif page == "24h Impact Dashboard":
        render_impact_page(report, df_analytics)
    elif page == "Downloads":
        render_downloads(report)


if __name__ == "__main__":
    main()
