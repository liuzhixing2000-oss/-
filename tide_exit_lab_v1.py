import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pybit.unified_trading import HTTP


# ============================================================
# Tide Exit Lab V1
# Compares multiple exit methods using the SAME Tide entries.
# No live trading. Research/backtest only.
# ============================================================

# ---------- Universe ----------
MIN_LISTING_DAYS = 120
MIN_TURNOVER_24H = 10_000_000
MAX_SYMBOLS = 40
BACKTEST_DAYS_15M = 180
BACKTEST_DAYS_1H = 210
VALIDATION_DAYS = 45

# ---------- Tide entry model (same as V4.1) ----------
LOOKBACK_BARS = 24
VOLUME_LOOKBACK = 24
VOLUME_MULTIPLIER = 1.5
LOWER_WICK_THRESHOLD = 0.35
COOLDOWN_BARS = 24

# ---------- Costs ----------
# Total round-trip fee + slippage deducted once per completed trade.
FEE_SLIPPAGE = 0.001

# ---------- Robust comparison ----------
MIN_TOTAL_TRADES = 20
MIN_VALIDATION_TRADES = 5

# ---------- Output ----------
SUMMARY_CSV = Path("exit_lab_summary.csv")
TRADES_CSV = Path("exit_lab_trades.csv")
BEST_BY_SYMBOL_CSV = Path("exit_lab_best_by_symbol.csv")

EXCLUDED_BASES = {
    "USDC", "USDE", "DAI", "FDUSD", "TUSD", "PYUSD", "USDD",
    "USD", "USDT", "EUR",
}
EXCLUDED_SYMBOLS = {
    "AAPLUSDT", "TSLAUSDT", "NVDAUSDT", "AMZNUSDT", "METAUSDT",
    "GOOGLUSDT", "MSFTUSDT",
}

http = HTTP(testnet=False)


def log(*parts) -> None:
    print(datetime.now(timezone.utc).isoformat(), *parts, flush=True)


# ============================================================
# Telegram (optional)
# ============================================================

def send_tg(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text},
            timeout=30,
        )
    except Exception as exc:
        log("Telegram error", repr(exc))


def send_tg_document(path: Path, caption: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id or not path.exists():
        return
    try:
        with path.open("rb") as f:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendDocument",
                data={"chat_id": chat_id, "caption": caption},
                files={"document": (path.name, f, "text/csv")},
                timeout=90,
            )
    except Exception as exc:
        log("Telegram document error", repr(exc))


# ============================================================
# Bybit data
# ============================================================

def get_universe() -> pd.DataFrame:
    rows, cursor = [], ""
    while True:
        kwargs = {"category": "linear", "status": "Trading", "limit": 1000}
        if cursor:
            kwargs["cursor"] = cursor
        result = http.get_instruments_info(**kwargs)["result"]
        rows.extend(result.get("list", []))
        cursor = result.get("nextPageCursor", "")
        if not cursor:
            break
        time.sleep(0.15)

    tickers = http.get_tickers(category="linear")["result"].get("list", [])
    turnovers = {
        item["symbol"]: float(item.get("turnover24h") or 0)
        for item in tickers
    }

    now_ms = int(time.time() * 1000)
    output = []
    for item in rows:
        symbol = item.get("symbol", "")
        base = item.get("baseCoin", "")
        launch = int(item.get("launchTime") or 0)
        age_days = (now_ms - launch) / 86_400_000 if launch else 0

        if item.get("quoteCoin") != "USDT":
            continue
        if item.get("settleCoin") != "USDT":
            continue
        if item.get("contractType") != "LinearPerpetual":
            continue
        if base in EXCLUDED_BASES or symbol in EXCLUDED_SYMBOLS:
            continue
        if age_days < MIN_LISTING_DAYS:
            continue

        turnover = turnovers.get(symbol, 0.0)
        if turnover < MIN_TURNOVER_24H:
            continue

        output.append({
            "symbol": symbol,
            "age_days": age_days,
            "turnover24h": turnover,
        })

    frame = pd.DataFrame(output)
    if frame.empty:
        raise RuntimeError("No eligible Bybit symbols found.")
    return frame.sort_values("turnover24h", ascending=False)


def fetch_klines(symbol: str, interval: str, days: int) -> pd.DataFrame:
    interval_minutes = int(interval)
    required = int(days * 24 * 60 / interval_minutes)
    rows = []
    end_ms = None

    while len(rows) < required:
        limit = min(1000, required - len(rows))
        kwargs = {
            "category": "linear",
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
        }
        if end_ms is not None:
            kwargs["end"] = end_ms

        batch = http.get_kline(**kwargs)["result"].get("list", [])
        if not batch:
            break

        rows.extend(batch)
        end_ms = min(int(row[0]) for row in batch) - 1
        if len(batch) < limit:
            break
        time.sleep(0.08)

    if not rows:
        raise RuntimeError(f"No kline data for {symbol} {interval}")

    frame = pd.DataFrame([{
        "open_time": pd.to_datetime(int(row[0]), unit="ms", utc=True),
        "open": float(row[1]),
        "high": float(row[2]),
        "low": float(row[3]),
        "close": float(row[4]),
        "volume": float(row[5]),
    } for row in rows])

    return (
        frame.sort_values("open_time")
        .drop_duplicates("open_time")
        .tail(required)
        .reset_index(drop=True)
    )


# ============================================================
# Entry model
# ============================================================

def build_model_frame(df15: pd.DataFrame, df1h: pd.DataFrame) -> pd.DataFrame:
    df15 = df15.copy()
    df1h = df1h.copy()

    # Only use information available at each timestamp.
    df1h["ma50"] = df1h["close"].rolling(50).mean()
    df1h["ma200"] = df1h["close"].rolling(200).mean()
    df1h["regime"] = np.where(
        df1h["ma50"] < df1h["ma200"],
        "downtrend",
        np.where(df1h["ma50"] > df1h["ma200"], "uptrend", "range"),
    )

    df = pd.merge_asof(
        df15.sort_values("open_time"),
        df1h[["open_time", "regime", "ma50", "ma200"]].sort_values("open_time"),
        on="open_time",
        direction="backward",
    )

    df["rolling_low"] = df["low"].rolling(LOOKBACK_BARS).min().shift(1)
    df["rolling_high"] = df["high"].rolling(LOOKBACK_BARS).max().shift(1)
    df["avg_volume"] = df["volume"].rolling(VOLUME_LOOKBACK).mean().shift(1)
    df["volume_multiple"] = np.where(
        df["avg_volume"] > 0,
        df["volume"] / df["avg_volume"],
        0.0,
    )
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["candle_range"] = df["high"] - df["low"]
    df["lower_wick_ratio"] = np.where(
        df["candle_range"] > 0,
        df["lower_wick"] / df["candle_range"],
        0.0,
    )

    # ATR(14), calculated with current and past bars only.
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = true_range.rolling(14).mean()

    df["raw_signal"] = (
        (df["regime"] == "downtrend")
        & (df["low"] < df["rolling_low"])
        & (df["close"] > df["rolling_low"])
        & (df["lower_wick_ratio"] > LOWER_WICK_THRESHOLD)
        & (df["volume_multiple"] > VOLUME_MULTIPLIER)
    )

    accepted = np.zeros(len(df), dtype=bool)
    last_entry = -10**9
    for idx in np.flatnonzero(df["raw_signal"].to_numpy()):
        if idx - last_entry >= COOLDOWN_BARS:
            accepted[idx] = True
            last_entry = idx
    df["signal"] = accepted
    return df


# ============================================================
# Exit engines
# ============================================================

@dataclass(frozen=True)
class ExitResult:
    exit_idx: int
    exit_price: float
    reason: str
    gross_return: float
    hold_bars: int
    mfe: float
    mae: float
    capture_ratio: float


def _path_stats(df: pd.DataFrame, entry_idx: int, exit_idx: int, entry_price: float) -> tuple[float, float]:
    path = df.iloc[entry_idx + 1: exit_idx + 1]
    if path.empty:
        return 0.0, 0.0
    mfe = float(path["high"].max() / entry_price - 1)
    mae = float(path["low"].min() / entry_price - 1)
    return mfe, mae


def _finish(
    df: pd.DataFrame,
    entry_idx: int,
    exit_idx: int,
    entry_price: float,
    exit_price: float,
    reason: str,
) -> ExitResult:
    gross = exit_price / entry_price - 1
    mfe, mae = _path_stats(df, entry_idx, exit_idx, entry_price)
    capture = np.nan
    if mfe > 0:
        capture = gross / mfe
    return ExitResult(
        exit_idx=exit_idx,
        exit_price=float(exit_price),
        reason=reason,
        gross_return=float(gross),
        hold_bars=int(exit_idx - entry_idx),
        mfe=float(mfe),
        mae=float(mae),
        capture_ratio=float(capture) if not np.isnan(capture) else np.nan,
    )


def exit_fixed(df: pd.DataFrame, entry_idx: int, bars: int) -> ExitResult | None:
    exit_idx = entry_idx + bars
    if exit_idx >= len(df):
        return None
    entry_price = float(df.iloc[entry_idx]["close"])
    exit_price = float(df.iloc[exit_idx]["close"])
    return _finish(df, entry_idx, exit_idx, entry_price, exit_price, f"fixed_{bars}")


def exit_rolling_high(df: pd.DataFrame, entry_idx: int, max_bars: int = 48) -> ExitResult | None:
    entry = df.iloc[entry_idx]
    entry_price = float(entry["close"])
    target = float(entry["rolling_high"])
    if not np.isfinite(target) or target <= entry_price:
        return exit_fixed(df, entry_idx, max_bars)

    last_idx = min(entry_idx + max_bars, len(df) - 1)
    if last_idx <= entry_idx:
        return None

    for idx in range(entry_idx + 1, last_idx + 1):
        if float(df.iloc[idx]["high"]) >= target:
            return _finish(df, entry_idx, idx, entry_price, target, "rolling_high_target")

    exit_price = float(df.iloc[last_idx]["close"])
    return _finish(df, entry_idx, last_idx, entry_price, exit_price, "rolling_high_timeout")


def exit_atr_trailing(
    df: pd.DataFrame,
    entry_idx: int,
    atr_multiple: float,
    max_bars: int = 48,
) -> ExitResult | None:
    entry = df.iloc[entry_idx]
    entry_price = float(entry["close"])
    atr = float(entry["atr14"])
    if not np.isfinite(atr) or atr <= 0:
        return None

    last_idx = min(entry_idx + max_bars, len(df) - 1)
    if last_idx <= entry_idx:
        return None

    highest = entry_price
    stop = entry_price - atr_multiple * atr

    for idx in range(entry_idx + 1, last_idx + 1):
        row = df.iloc[idx]

        # Conservative bar treatment: check the previously established stop first.
        if float(row["low"]) <= stop:
            return _finish(
                df, entry_idx, idx, entry_price, stop,
                f"atr_{atr_multiple:.1f}_trailing_stop",
            )

        highest = max(highest, float(row["high"]))
        stop = max(stop, highest - atr_multiple * atr)

    exit_price = float(df.iloc[last_idx]["close"])
    return _finish(
        df, entry_idx, last_idx, entry_price, exit_price,
        f"atr_{atr_multiple:.1f}_timeout",
    )


def exit_mfe_giveback(
    df: pd.DataFrame,
    entry_idx: int,
    giveback_fraction: float,
    activation_atr: float = 1.0,
    max_bars: int = 48,
) -> ExitResult | None:
    """Exit when a chosen fraction of maximum favorable excursion is given back.

    The rule activates only after price has moved activation_atr * ATR in favor.
    The stop is based only on highs observed before the current bar.
    """
    entry = df.iloc[entry_idx]
    entry_price = float(entry["close"])
    atr = float(entry["atr14"])
    if not np.isfinite(atr) or atr <= 0:
        return None

    last_idx = min(entry_idx + max_bars, len(df) - 1)
    if last_idx <= entry_idx:
        return None

    highest = entry_price
    activated = False
    stop = -np.inf

    for idx in range(entry_idx + 1, last_idx + 1):
        row = df.iloc[idx]

        if activated and float(row["low"]) <= stop:
            return _finish(
                df, entry_idx, idx, entry_price, stop,
                f"mfe_giveback_{giveback_fraction:.0%}",
            )

        highest = max(highest, float(row["high"]))
        favorable = highest - entry_price

        if favorable >= activation_atr * atr:
            activated = True
            stop = max(stop, highest - giveback_fraction * favorable)

    exit_price = float(df.iloc[last_idx]["close"])
    return _finish(
        df, entry_idx, last_idx, entry_price, exit_price,
        f"mfe_giveback_{giveback_fraction:.0%}_timeout",
    )


def exit_hybrid(
    df: pd.DataFrame,
    entry_idx: int,
    max_bars: int = 48,
    atr_multiple: float = 1.5,
) -> ExitResult | None:
    """50% at rolling-high target, 50% with ATR trail; otherwise both trail/timeout."""
    entry = df.iloc[entry_idx]
    entry_price = float(entry["close"])
    target = float(entry["rolling_high"])
    atr = float(entry["atr14"])
    if not np.isfinite(atr) or atr <= 0:
        return None

    last_idx = min(entry_idx + max_bars, len(df) - 1)
    if last_idx <= entry_idx:
        return None

    highest = entry_price
    stop = entry_price - atr_multiple * atr
    target_hit = False
    target_idx = None
    target_price = None

    for idx in range(entry_idx + 1, last_idx + 1):
        row = df.iloc[idx]

        # Existing stop is checked before current-bar high updates.
        if float(row["low"]) <= stop:
            trail_price = stop
            if target_hit:
                blended = 0.5 * float(target_price) + 0.5 * trail_price
                reason = "hybrid_target_plus_trail"
            else:
                blended = trail_price
                reason = "hybrid_trail_only"
            return _finish(df, entry_idx, idx, entry_price, blended, reason)

        if (
            not target_hit
            and np.isfinite(target)
            and target > entry_price
            and float(row["high"]) >= target
        ):
            target_hit = True
            target_idx = idx
            target_price = target

        highest = max(highest, float(row["high"]))
        stop = max(stop, highest - atr_multiple * atr)

    timeout_close = float(df.iloc[last_idx]["close"])
    if target_hit:
        blended = 0.5 * float(target_price) + 0.5 * timeout_close
        reason = "hybrid_target_plus_timeout"
    else:
        blended = timeout_close
        reason = "hybrid_timeout"
    return _finish(df, entry_idx, last_idx, entry_price, blended, reason)


EXIT_METHODS = {
    "fixed_3h": lambda df, idx: exit_fixed(df, idx, 12),
    "fixed_6h": lambda df, idx: exit_fixed(df, idx, 24),
    "fixed_9h": lambda df, idx: exit_fixed(df, idx, 36),
    "fixed_12h": lambda df, idx: exit_fixed(df, idx, 48),
    "rolling_high_12h_cap": lambda df, idx: exit_rolling_high(df, idx, 48),
    "atr_trail_1.0": lambda df, idx: exit_atr_trailing(df, idx, 1.0, 48),
    "atr_trail_1.5": lambda df, idx: exit_atr_trailing(df, idx, 1.5, 48),
    "atr_trail_2.0": lambda df, idx: exit_atr_trailing(df, idx, 2.0, 48),
    "mfe_giveback_30pct": lambda df, idx: exit_mfe_giveback(df, idx, 0.30, 1.0, 48),
    "mfe_giveback_40pct": lambda df, idx: exit_mfe_giveback(df, idx, 0.40, 1.0, 48),
    "mfe_giveback_50pct": lambda df, idx: exit_mfe_giveback(df, idx, 0.50, 1.0, 48),
    "hybrid_target_atr1.5": lambda df, idx: exit_hybrid(df, idx, 48, 1.5),
}


# ============================================================
# Backtest and metrics
# ============================================================

def backtest_exits(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for entry_idx in np.flatnonzero(df["signal"].to_numpy()):
        entry = df.iloc[entry_idx]
        entry_price = float(entry["close"])

        for method_name, method in EXIT_METHODS.items():
            result = method(df, entry_idx)
            if result is None:
                continue

            records.append({
                "symbol": symbol,
                "method": method_name,
                "entry_time": entry["open_time"],
                "entry_price": entry_price,
                "exit_time": df.iloc[result.exit_idx]["open_time"],
                "exit_price": result.exit_price,
                "exit_reason": result.reason,
                "gross_return": result.gross_return,
                "net_return": result.gross_return - FEE_SLIPPAGE,
                "hold_bars": result.hold_bars,
                "hold_hours": result.hold_bars * 0.25,
                "mfe": result.mfe,
                "mae": result.mae,
                "capture_ratio": result.capture_ratio,
                "wick_ratio": float(entry["lower_wick_ratio"]),
                "volume_multiple": float(entry["volume_multiple"]),
                "rolling_high": float(entry["rolling_high"]),
                "signal_low": float(entry["low"]),
            })

    return pd.DataFrame(records)


def max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1))


def profit_factor(returns: np.ndarray) -> float:
    gains = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())
    if losses == 0:
        return np.inf if gains > 0 else np.nan
    return gains / losses


def summarize_group(group: pd.DataFrame) -> pd.Series:
    returns = group["net_return"].to_numpy(dtype=float)
    wins = returns[returns > 0]
    losses = returns[returns < 0]

    return pd.Series({
        "trades": len(group),
        "total_return": float(np.prod(1 + returns) - 1) if len(returns) else 0.0,
        "expectancy": float(np.mean(returns)) if len(returns) else np.nan,
        "median_return": float(np.median(returns)) if len(returns) else np.nan,
        "win_rate": float(np.mean(returns > 0)) if len(returns) else np.nan,
        "avg_win": float(np.mean(wins)) if len(wins) else np.nan,
        "avg_loss": float(np.mean(losses)) if len(losses) else np.nan,
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown(returns),
        "avg_hold_hours": float(group["hold_hours"].mean()),
        "avg_mfe": float(group["mfe"].mean()),
        "avg_mae": float(group["mae"].mean()),
        "median_capture_ratio": float(group["capture_ratio"].replace([np.inf, -np.inf], np.nan).median()),
    })


def build_summary(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()

    max_time = trades["entry_time"].max()
    validation_start = max_time - pd.Timedelta(days=VALIDATION_DAYS)
    trades = trades.copy()
    trades["sample"] = np.where(
        trades["entry_time"] >= validation_start,
        "validation",
        "train",
    )

    full = (
        trades.groupby(["symbol", "method"], observed=True)
        .apply(summarize_group, include_groups=False)
        .reset_index()
    )

    validation = (
        trades[trades["sample"] == "validation"]
        .groupby(["symbol", "method"], observed=True)
        .apply(summarize_group, include_groups=False)
        .reset_index()
        .add_prefix("validation_")
        .rename(columns={
            "validation_symbol": "symbol",
            "validation_method": "method",
        })
    )

    summary = full.merge(validation, on=["symbol", "method"], how="left")

    pooled = (
        trades.groupby("method", observed=True)
        .apply(summarize_group, include_groups=False)
        .reset_index()
    )
    pooled["symbol"] = "__ALL_SYMBOLS__"

    pooled_validation = (
        trades[trades["sample"] == "validation"]
        .groupby("method", observed=True)
        .apply(summarize_group, include_groups=False)
        .reset_index()
        .add_prefix("validation_")
        .rename(columns={"validation_method": "method"})
    )

    pooled = pooled.merge(pooled_validation, on="method", how="left")
    summary = pd.concat([summary, pooled], ignore_index=True, sort=False)

    eligible = (
        (summary["trades"] >= MIN_TOTAL_TRADES)
        & (summary["validation_trades"].fillna(0) >= MIN_VALIDATION_TRADES)
    )
    summary["eligible"] = eligible

    # Ranking emphasizes out-of-sample expectancy, then drawdown and consistency.
    summary["robust_score"] = np.nan
    for symbol, idx in summary.groupby("symbol").groups.items():
        pool_idx = list(idx)
        pool = summary.loc[pool_idx]
        valid = pool[pool["eligible"]].copy()
        if valid.empty:
            continue

        score = (
            0.45 * valid["validation_expectancy"].rank(pct=True)
            + 0.15 * valid["validation_median_return"].rank(pct=True)
            + 0.10 * valid["validation_win_rate"].rank(pct=True)
            + 0.10 * valid["validation_profit_factor"].replace(np.inf, 999).rank(pct=True)
            + 0.10 * valid["validation_max_drawdown"].rank(pct=True)
            + 0.05 * valid["expectancy"].rank(pct=True)
            + 0.05 * valid["median_capture_ratio"].fillna(-999).rank(pct=True)
        )
        summary.loc[valid.index, "robust_score"] = score

    return summary.sort_values(
        ["symbol", "eligible", "robust_score", "validation_expectancy"],
        ascending=[True, False, False, False],
        na_position="last",
    )


def best_by_symbol(summary: pd.DataFrame) -> pd.DataFrame:
    real_symbols = summary[summary["symbol"] != "__ALL_SYMBOLS__"].copy()
    eligible = real_symbols[real_symbols["eligible"]].copy()
    if eligible.empty:
        return pd.DataFrame()
    return (
        eligible.sort_values(
            ["symbol", "robust_score", "validation_expectancy"],
            ascending=[True, False, False],
        )
        .groupby("symbol", as_index=False)
        .first()
        .sort_values("validation_expectancy", ascending=False)
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    universe = get_universe().head(MAX_SYMBOLS)
    log("Exit Lab symbols:", len(universe))

    all_trades = []
    for idx, row in enumerate(universe.itertuples(index=False), start=1):
        try:
            log(f"[{idx}/{len(universe)}] {row.symbol}")
            df15 = fetch_klines(row.symbol, "15", BACKTEST_DAYS_15M)
            df1h = fetch_klines(row.symbol, "60", BACKTEST_DAYS_1H)
            model = build_model_frame(df15, df1h)
            symbol_trades = backtest_exits(row.symbol, model)
            if not symbol_trades.empty:
                all_trades.append(symbol_trades)
            log(row.symbol, "signals:", int(model["signal"].sum()))
        except Exception as exc:
            log("Failed", row.symbol, repr(exc))

    if not all_trades:
        raise RuntimeError("No exit-lab trades were generated.")

    trades = pd.concat(all_trades, ignore_index=True)
    summary = build_summary(trades)
    winners = best_by_symbol(summary)

    trades.to_csv(TRADES_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    winners.to_csv(BEST_BY_SYMBOL_CSV, index=False)

    global_rows = summary[
        (summary["symbol"] == "__ALL_SYMBOLS__")
        & summary["eligible"]
    ].sort_values(
        ["robust_score", "validation_expectancy"],
        ascending=[False, False],
    )

    lines = [
        "🧪 Tide Exit Lab V1 complete",
        "",
        f"Symbols tested: {len(universe)}",
        f"Exit methods: {len(EXIT_METHODS)}",
        f"Validation window: last {VALIDATION_DAYS} days",
        "",
        "Top pooled exit methods:",
    ]

    for row in global_rows.head(5).itertuples(index=False):
        lines.extend([
            f"{row.method}",
            f"Validation expectancy: {row.validation_expectancy:.3%}",
            f"Validation win rate: {row.validation_win_rate:.1%}",
            f"Validation max DD: {row.validation_max_drawdown:.1%}",
            f"All-period expectancy: {row.expectancy:.3%}",
            "",
        ])

    text = "\n".join(lines)
    send_tg(text)
    send_tg_document(SUMMARY_CSV, "Tide Exit Lab summary")
    send_tg_document(BEST_BY_SYMBOL_CSV, "Best exit method by symbol")
    send_tg_document(TRADES_CSV, "All Tide Exit Lab trades")

    print("\n" + text)
    print(f"\nSaved: {SUMMARY_CSV}, {BEST_BY_SYMBOL_CSV}, {TRADES_CSV}")


if __name__ == "__main__":
    main()
