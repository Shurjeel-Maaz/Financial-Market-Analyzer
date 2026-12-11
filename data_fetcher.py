from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

MARKET_DEFAULT_TICKERS = {
    "Cryptocurrency": {
        "Bitcoin (BTC)": "BTC-USD",
        "Ethereum (ETH)": "ETH-USD",
        "Solana (SOL)": "SOL-USD",
    },
    "Gold": {
        "Gold Futures (COMEX)": "GC=F",
        "SPDR Gold Shares ETF": "GLD",
    },
    "Silver": {
        "Silver Futures (COMEX)": "SI=F",
        "iShares Silver Trust ETF": "SLV",
    },
    "Stocks": {
        "S&P 500 Index": "^GSPC",
        "Apple Inc.": "AAPL",
        "Microsoft Corp.": "MSFT",
        "NVIDIA Corp.": "NVDA",
    },
    "Foreign Exchange (Forex)": {
        "EUR/USD": "EURUSD=X",
        "GBP/USD": "GBPUSD=X",
        "USD/PKR": "PKR=X",
        "USD/JPY": "JPY=X",
    },
    "Other Assets": {
        "Crude Oil WTI": "CL=F",
        "10-Year US Treasury Yield": "^TNX",
    },
}

TIMEFRAME_CONFIG = {
    "10 Years": {"period": "10y", "interval": "1wk"},
    "5 Years": {"period": "5y", "interval": "1wk"},
    "2 Years": {"period": "2y", "interval": "1d"},
    "1 Year": {"period": "1y", "interval": "1d"},
    "1 Month": {"period": "1mo", "interval": "1d"},
    "1 Week": {"period": "5d", "interval": "60m"},
    "1 Day": {"period": "1d", "interval": "15m"},
}


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def fetch_market_data(ticker: str, timeframe: str) -> dict:
    """Fetches historical market data and calculates factual technical indicators."""
    config = TIMEFRAME_CONFIG.get(timeframe, {"period": "1y", "interval": "1d"})

    try:
        asset = yf.Ticker(ticker)
        df = asset.history(period=config["period"], interval=config["interval"])

        if df is None or df.empty or len(df) < 2:
            return {
                "error": (
                    f"No reliable historical data returned for ticker '{ticker}'. "
                    "Please verify the symbol."
                )
            }

        df = df.dropna(subset=["Close"])
        if len(df) < 2:
            return {
                "error": (
                    f"Insufficient clean historical rows for ticker '{ticker}' "
                    f"over timeframe '{timeframe}'."
                )
            }

        latest_timestamp = df.index[-1]
        if getattr(latest_timestamp, "tzinfo", None) is None:
            latest_ts_str = latest_timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
        else:
            latest_ts_str = latest_timestamp.astimezone(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )

        sma_20_window = min(20, len(df))
        sma_50_window = min(50, len(df))
        rsi_window = min(14, max(2, len(df) // 2))

        df["SMA_20"] = df["Close"].rolling(window=sma_20_window).mean()
        df["SMA_50"] = df["Close"].rolling(window=sma_50_window).mean()
        df["RSI_14"] = calculate_rsi(df["Close"], period=rsi_window)

        start_price = float(df["Close"].iloc[0])
        end_price = float(df["Close"].iloc[-1])
        high_price = float(df["High"].max())
        low_price = float(df["Low"].min())
        pct_change = ((end_price - start_price) / start_price) * 100 if start_price else 0.0
        volatility = float(df["Close"].pct_change().std() * np.sqrt(len(df)) * 100)

        info = {"name": ticker, "currency": "USD"}
        try:
            raw_info = asset.info or {}
            info = {
                "name": raw_info.get("shortName") or raw_info.get("longName") or ticker,
                "currency": raw_info.get("currency", "USD"),
                "sector": raw_info.get("sector", "N/A"),
                "market_cap": raw_info.get("marketCap", "N/A"),
                "pe_ratio": raw_info.get("trailingPE", "N/A"),
                "fifty_two_week_high": raw_info.get("fiftyTwoWeekHigh", "N/A"),
                "fifty_two_week_low": raw_info.get("fiftyTwoWeekLow", "N/A"),
            }
        except Exception:
            pass

        step = max(1, len(df) // 15)
        sampled_df = df.iloc[::step][["Close"]].copy()
        if df.index[-1] not in sampled_df.index:
            sampled_df = pd.concat([sampled_df, df.iloc[[-1]][["Close"]]])

        trajectory = [
            {
                "date": idx.strftime("%Y-%m-%d %H:%M"),
                "close": round(float(row["Close"]), 4),
            }
            for idx, row in sampled_df.iterrows()
        ]

        latest_sma_20 = df["SMA_20"].iloc[-1]
        latest_sma_50 = df["SMA_50"].iloc[-1]
        latest_rsi_14 = df["RSI_14"].iloc[-1]

        summary = {
            "ticker": ticker,
            "asset_name": info.get("name", ticker),
            "currency": info.get("currency", "USD"),
            "timeframe": timeframe,
            "data_source": f"Yahoo Finance (https://finance.yahoo.com/quote/{ticker})",
            "latest_data_timestamp": latest_ts_str,
            "retrieval_time_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            "start_price": round(start_price, 4),
            "latest_price": round(end_price, 4),
            "period_high_resistance": round(high_price, 4),
            "period_low_support": round(low_price, 4),
            "period_return_pct": round(pct_change, 2),
            "period_volatility_pct": (
                round(volatility, 2) if not np.isnan(volatility) else "N/A"
            ),
            "latest_sma_20": (
                round(float(latest_sma_20), 4)
                if not np.isnan(latest_sma_20)
                else "N/A"
            ),
            "latest_sma_50": (
                round(float(latest_sma_50), 4)
                if not np.isnan(latest_sma_50)
                else "N/A"
            ),
            "latest_rsi_14": (
                round(float(latest_rsi_14), 2)
                if not np.isnan(latest_rsi_14)
                else "N/A"
            ),
            "fundamentals": info,
            "sampled_price_trajectory": trajectory,
        }

        return {"df": df, "summary": summary}

    except Exception as exc:
        return {"error": f"Failed to retrieve market data ({type(exc).__name__})."}