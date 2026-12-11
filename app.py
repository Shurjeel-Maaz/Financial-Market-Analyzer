import os
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_fetcher import MARKET_DEFAULT_TICKERS, TIMEFRAME_CONFIG, fetch_market_data
from ai_analyzer import generate_market_report
from pdf_generator import create_pdf_report


def ensure_groq_api_key_in_env() -> bool:
    """Loads GROQ_API_KEY into os.environ from env or st.secrets without exposing it."""
    if os.environ.get("GROQ_API_KEY"):
        return True
    try:
        secret_val = st.secrets.get("GROQ_API_KEY")
        if secret_val:
            os.environ["GROQ_API_KEY"] = str(secret_val)
            return True
    except Exception:
        pass
    return False


st.set_page_config(
    page_title="AI Financial Market Analyst",
    page_icon="📈",
    layout="wide"
)

st.title("AI-Powered Financial Market Analysis & Overview")
st.markdown(
    "Select a financial market, asset, and time horizon to retrieve historical market data, "
    "inspect technical charts, and generate a structured AI report using Groq."
)
st.divider()

has_api_key = ensure_groq_api_key_in_env()
if not has_api_key:
    st.info(
        "Backend `GROQ_API_KEY` environment variable is not set yet. "
        "Set it in your environment, Colab launch cell, or Streamlit Secrets before generating AI reports."
    )

col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.0, 1.1])

with col1:
    market_category = st.selectbox(
        "1. Financial Market",
        options=list(MARKET_DEFAULT_TICKERS.keys())
    )

with col2:
    preset_assets = MARKET_DEFAULT_TICKERS[market_category]
    selected_preset = st.selectbox(
        "2. Preset Asset",
        options=list(preset_assets.keys())
    )

with col3:
    timeframe = st.selectbox(
        "3. Analysis Time Frame",
        options=list(TIMEFRAME_CONFIG.keys()),
        index=3
    )

with col4:
    free_model = st.selectbox(
        "4. Groq Free-Tier Model",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0
    )

custom_ticker = st.text_input(
    "Optional: Custom Ticker Symbol (overrides preset asset)",
    placeholder="e.g., AAPL, BTC-USD, ETH-USD, GC=F, EURUSD=X, PKR=X, ^GSPC"
).strip().upper()

active_ticker = custom_ticker if custom_ticker else preset_assets[selected_preset]

analyze_clicked = st.button("Analyze Market", type="primary", use_container_width=True)

if analyze_clicked:
    with st.spinner("Fetching historical market data and technical indicators for " + active_ticker + "..."):
        market_result = fetch_market_data(active_ticker, timeframe)

    if "error" in market_result:
        st.error(market_result["error"])
        st.info(
            "Check ticker formatting: Stocks use symbols like AAPL, Crypto uses BTC-USD, "
            "Forex uses EURUSD=X or PKR=X, Gold/Silver use GC=F or SI=F, and indices use ^GSPC."
        )
    else:
        df = market_result["df"]
        summary = market_result["summary"]

        source_url = summary["data_source"].split("(")[-1].rstrip(")")
        st.caption(
            "Data Source: [" + summary["data_source"].split(" (")[0] + "](" + source_url + ") | "
            "Latest Available Market Data: `" + str(summary["latest_data_timestamp"]) + "`"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Latest Price", f"{summary['latest_price']} {summary['currency']}", f"{summary['period_return_pct']:+.2f}%")
        m2.metric("Period High", f"{summary['period_high_resistance']}")
        m3.metric("Period Low", f"{summary['period_low_support']}")
        m4.metric("RSI (14)", f"{summary['latest_rsi_14']}")
        m5.metric("SMA (20)", f"{summary['latest_sma_20']}")

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            vertical_spacing=0.06, row_heights=[0.75, 0.25]
        )

        fig.add_trace(
            go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"],
                low=df["Low"], close=df["Close"], name="Price"
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["SMA_20"], line=dict(color="#FFA500", width=1.5), name="SMA 20"),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["SMA_50"], line=dict(color="#00BFFF", width=1.5), name="SMA 50"),
            row=1, col=1
        )
        if "Volume" in df.columns and df["Volume"].sum() > 0:
            fig.add_trace(
                go.Bar(x=df.index, y=df["Volume"], marker_color="rgba(100, 149, 237, 0.4)", name="Volume"),
                row=2, col=1
            )

        fig.update_layout(
            title=f"{summary['asset_name']} ({summary['ticker']}) - {timeframe} Price & Indicators",
            xaxis_rangeslider_visible=False,
            height=520,
            template="plotly_dark",
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Allow selecting free model inside ai_analyzer if supported
        try:
            import ai_analyzer
            ai_analyzer.MODEL_ID = free_model
        except Exception:
            pass

        with st.spinner("Generating AI financial analysis report via Groq (" + free_model + ")..."):
            report_text = generate_market_report(market_category, summary)

        st.divider()
        st.markdown(report_text)

        st.divider()
        pdf_bytes = create_pdf_report(summary, report_text)
        st.download_button(
            label="Download Full Analysis Report (PDF)",
            data=pdf_bytes,
            file_name=f"{summary['ticker']}_{timeframe.replace(' ', '_')}_Analysis.pdf",
            mime="application/pdf",
            use_container_width=True
        )

st.divider()
st.warning(
    "Financial Disclaimer: This application generates AI market analysis grounded in historical market data "
    "for informational and educational purposes only. AI-generated outlooks are speculative interpretations, not "
    "guaranteed outcomes or personalized investment advice."
)