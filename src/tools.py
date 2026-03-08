"""
Stock helper API tools: price over periods, MACD, MAs, RSI, Bollinger Bands, ATR, news, and current time.
Uses yfinance for market data.
"""
from typing import Optional
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
from langchain_core.tools import tool


@tool
def get_current_time() -> str:
    """Get the current UTC date and time.

    Returns an ISO 8601 string and a human-readable string.
    Use this whenever you need to know what "now" means.
    """
    now_utc = datetime.now(timezone.utc)
    iso = now_utc.isoformat()
    pretty = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    return f"iso: {iso}\npretty: {pretty}"


def _get_history(symbol: str, period: str) -> pd.DataFrame:
    """Fetch adjusted close history for a symbol."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for symbol {symbol}. Check ticker and period.")
    return df


@tool
def get_stock_price(
    symbol: str,
    period: str = "1y",
) -> str:
    """Get stock price over a time period. Returns open, high, low, close, volume and % change.
    symbol: Stock ticker (e.g. AAPL, MSFT, NVDA).
    period: Valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max.
    """
    try:
        df = _get_history(symbol.upper(), period)
        if df.empty or len(df) < 2:
            return f"Insufficient data for {symbol} over {period}."
        last = df.iloc[-1]
        first = df.iloc[0]
        close_last = last["Close"]
        close_first = first["Close"]
        pct_change = ((close_last - close_first) / close_first * 100) if close_first else 0
        avg_volume = df["Volume"].mean()
        recent_volume = last["Volume"] if "Volume" in df.columns else None
        volume_trend = (
            "higher than average" if recent_volume and avg_volume and recent_volume > avg_volume
            else "lower than average"
        ) if recent_volume and avg_volume else "N/A"
        return (
            f"Stock: {symbol.upper()}\n"
            f"Period: {period}\n"
            f"Start close: {close_first:.2f}\n"
            f"End close: {close_last:.2f}\n"
            f"Change: {pct_change:+.2f}%\n"
            f"Volume trend: {volume_trend}\n"
            f"Latest OHLC: O={last['Open']:.2f} H={last['High']:.2f} L={last['Low']:.2f} C={close_last:.2f}"
        )
    except Exception as e:
        return f"Error fetching price for {symbol}: {e}"


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI (Relative Strength Index)."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-10)
    return 100 - (100 / (1 + rs))


def _bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger Bands: middle (SMA), upper, lower."""
    middle = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute ATR (Average True Range)."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


@tool
def get_stock_indicators(
    symbol: str,
    period: str = "6mo",
    fast_ma: int = 12,
    slow_ma: int = 26,
    signal_ma: int = 9,
    ma_periods: Optional[str] = "20,50",
    rsi_period: int = 14,
    bb_window: int = 20,
    bb_std: float = 2.0,
    atr_period: int = 14,
) -> str:
    """Get technical indicators: MACD, MAs, RSI, Bollinger Bands, and ATR.
    symbol: Stock ticker (e.g. AAPL, MSFT).
    period: Data period: 1mo, 3mo, 6mo, 1y, 2y, etc.
    fast_ma, slow_ma, signal_ma: MACD parameters (default 12, 26, 9).
    ma_periods: Comma-separated MA periods, e.g. '20,50' for 20-day and 50-day MAs.
    rsi_period: RSI lookback (default 14).
    bb_window, bb_std: Bollinger Bands window and std multiplier (default 20, 2).
    atr_period: ATR lookback (default 14).
    """
    try:
        min_days = max(slow_ma + signal_ma, rsi_period + 1, bb_window, atr_period + 1)
        df = _get_history(symbol.upper(), period)
        if df.empty or len(df) < min_days:
            return f"Not enough data for {symbol} over {period} (need at least {min_days} days)."
        close = df["Close"]
        current_price = close.iloc[-1]

        # MACD
        ema_fast = close.ewm(span=fast_ma, adjust=False).mean()
        ema_slow = close.ewm(span=slow_ma, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal_ma, adjust=False).mean()
        histogram = macd_line - signal_line
        last_macd = macd_line.iloc[-1]
        last_signal = signal_line.iloc[-1]
        last_hist = histogram.iloc[-1]

        # Moving averages
        periods = [int(x.strip()) for x in ma_periods.split(",") if x.strip()]
        ma_parts = []
        for p in periods:
            if len(df) >= p:
                ma = close.rolling(window=p).mean().iloc[-1]
                ma_parts.append(f"MA({p}): {ma:.2f}")
        ma_str = "; ".join(ma_parts) if ma_parts else "N/A"

        # RSI
        rsi = _rsi(close, rsi_period)
        last_rsi = rsi.iloc[-1]

        # Bollinger Bands
        bb_upper, bb_mid, bb_lower = _bollinger(close, bb_window, bb_std)
        last_bb_upper = bb_upper.iloc[-1]
        last_bb_mid = bb_mid.iloc[-1]
        last_bb_lower = bb_lower.iloc[-1]

        # ATR
        atr = _atr(df, atr_period)
        last_atr = atr.iloc[-1]

        return (
            f"Stock: {symbol.upper()} (period: {period})\n"
            f"Current close: {current_price:.2f}\n"
            f"MACD ({fast_ma},{slow_ma},{signal_ma}): line={last_macd:.4f}, signal={last_signal:.4f}, histogram={last_hist:.4f}\n"
            f"Moving averages: {ma_str}\n"
            f"RSI({rsi_period}): {last_rsi:.1f}\n"
            f"Bollinger Bands({bb_window},{bb_std}): upper={last_bb_upper:.2f}, middle={last_bb_mid:.2f}, lower={last_bb_lower:.2f}\n"
            f"ATR({atr_period}): {last_atr:.2f}"
        )
    except Exception as e:
        return f"Error computing indicators for {symbol}: {e}"


@tool
def get_stock_news(symbol: str, count: int = 10) -> str:
    """Search for recent news related to a stock.
    symbol: Stock ticker (e.g. AAPL, MSFT, NVDA).
    count: Number of news articles to fetch (default 10, max ~20).
    Returns titles, summaries, publication dates, and sources. Use this to gather context for analysis.
    """
    try:
        ticker = yf.Ticker(symbol.upper())
        raw = ticker.get_news(count=min(count, 20))
        if not raw:
            return f"No news found for {symbol.upper()}."
        lines = [f"News for {symbol.upper()} (most recent first):\n"]
        for i, item in enumerate(raw, 1):
            content = item.get("content", item) if isinstance(item, dict) else {}
            if isinstance(content, dict):
                title = content.get("title", "N/A")
                summary = content.get("summary", "")
                pub = content.get("pubDate", "")
                provider = content.get("provider", {})
                source = provider.get("displayName", "Unknown") if isinstance(provider, dict) else "Unknown"
                lines.append(f"{i}. {title}")
                if summary:
                    lines.append(f"   Summary: {summary[:500]}{'...' if len(summary) > 500 else ''}")
                lines.append(f"   Date: {pub} | Source: {source}\n")
        return "\n".join(lines)
    except Exception as e:
        return f"Error fetching news for {symbol}: {e}"
