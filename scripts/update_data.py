#!/usr/bin/env python3
"""
自動抓取 00631L 還原日線與大盤指標，計算 2022-11-30 起算之動態對數線性回歸 (OLS)，
並輸出 data/latest.json 與 data/history.json 供 GitHub Pages 前端讀取。
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ====== 基本設定 ======
BASE_DATE = pd.Timestamp("2022-11-30")  # ChatGPT 發布日 (x = 0)
TARGET_SYMBOL = "00631L.TW"
BAND_1 = math.sqrt(1.4)  # ≈ 1.1832159566
BAND_2 = 1.4

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TZ_TW = timezone(timedelta(hours=8))


def fetch_close_series(symbol: str, start: str = "2022-11-25") -> pd.DataFrame:
    """從 Yahoo Finance 取得還原收盤價與成交量。"""
    df = yf.download(
        symbol,
        start=start,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


def heal_split_discontinuity(close: pd.Series) -> pd.Series:
    """
    防護機制：若資料源在 1 拆 22（或任意大比例分割）當日尚未完整回溯還原，
    偵測單日暴跌超過 70%（比例 < 0.3）或暴漲超過 250%（比例 > 3.5）的異常斷層並向後正規化。
    """
    vals = close.astype(float).to_numpy().copy()
    ratios = vals[1:] / vals[:-1]
    for i, r in enumerate(ratios):
        if r < 0.25 or r > 4.0:
            # 異常斷層：將斷層前所有價格乘上比例 r，使前後連續
            vals[: i + 1] *= r
    return pd.Series(vals, index=close.index, name=close.name)


def calc_pct_dist(price: float, level: float) -> float:
    return round((price - level) / level * 100.0, 2)


def classify_zone(price: float, bands: dict) -> dict:
    if price < bands["lower2"]:
        return {
            "key": "extreme_low",
            "label": "極端超跌區（Lower 2 下方）",
            "short": "極端低估",
            "color": "#10b981",
            "summary": "低於動態回歸 -2 倍軌道，屬於歷史極端折價區間，現股部位宜續抱、分批低接，不宜殺低。",
        }
    if price < bands["lower1"]:
        return {
            "key": "low",
            "label": "相對低估區（Lower 2 ～ Lower 1）",
            "short": "相對低估",
            "color": "#34d399",
            "summary": "位於核心趨勢線下方低估帶，具中長期安全邊際，可維持現股核心配置並於回測時分批承接。",
        }
    if price <= bands["upper1"]:
        return {
            "key": "fair",
            "label": "合理價值區（Lower 1 ～ Upper 1）",
            "short": "合理區間",
            "color": "#60a5fa",
            "summary": "貼近長期對數成長軌道，建議維持紀律續抱，視大盤籌碼與資金節奏定期定額。",
        }
    if price <= bands["upper2"]:
        return {
            "key": "high",
            "label": "相對偏高區（Upper 1 ～ Upper 2）",
            "short": "相對偏高",
            "color": "#f59e0b",
            "summary": "高於趨勢線顯著正乖離，宜控管槓桿曝險、避免急漲追高。",
        }
    return {
        "key": "extreme_high",
        "label": "極端過熱區（Upper 2 上方）",
        "short": "極端過熱",
        "color": "#ef4444",
        "summary": "突破動態回歸 +2 倍軌道，風險報酬比轉差，建議分批再平衡或鎖定部分獲利。",
    }


def fetch_indicator(symbol: str, days: int = 120) -> dict | None:
    start = (datetime.now(TZ_TW) - timedelta(days=days)).strftime("%Y-%m-%d")
    df = fetch_close_series(symbol, start=start)
    if len(df) < 2:
        return None
    last = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2])
    chg = last - prev
    chg_pct = chg / prev * 100.0 if prev else 0.0
    ma60 = float(df["Close"].tail(60).mean()) if len(df) >= 20 else None
    ma60_dev = (last - ma60) / ma60 * 100.0 if ma60 else None
    return {
        "symbol": symbol,
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(last, 4 if symbol == "TWD=X" else 2),
        "prev_close": round(prev, 4 if symbol == "TWD=X" else 2),
        "change": round(chg, 4 if symbol == "TWD=X" else 2),
        "change_pct": round(chg_pct, 2),
        "volume": int(df["Volume"].iloc[-1]) if not pd.isna(df["Volume"].iloc[-1]) else 0,
        "ma60": round(ma60, 2) if ma60 else None,
        "ma60_dev_pct": round(ma60_dev, 2) if ma60_dev is not None else None,
    }


def main() -> None:
    df = fetch_close_series(TARGET_SYMBOL, start="2022-11-25")
    if df.empty:
        raise RuntimeError(f"無法從 Yahoo Finance 取得 {TARGET_SYMBOL} 歷史資料")

    # 僅保留 BASE_DATE (2022-11-30) 之後的交易日
    df = df.loc[df.index >= BASE_DATE].copy()
    raw_close = df["Close"].copy()
    adj_close = heal_split_discontinuity(raw_close)
    df["AdjClose"] = adj_close

    # 計算 x = 距離 2022-11-30 的日曆天數
    df["x"] = (df.index - BASE_DATE).days.astype(float)
    df["ln_y"] = np.log(df["AdjClose"].astype(float))

    # OLS 對數線性回歸: ln(y) = intercept + slope * x
    slope, intercept = np.polyfit(df["x"].to_numpy(), df["ln_y"].to_numpy(), 1)
    y_hat_ln = intercept + slope * df["x"].to_numpy()
    ss_res = float(np.sum((df["ln_y"].to_numpy() - y_hat_ln) ** 2))
    ss_tot = float(np.sum((df["ln_y"].to_numpy() - np.mean(df["ln_y"].to_numpy())) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # 動態軌道
    df["trend"] = np.exp(y_hat_ln)
    df["upper1"] = df["trend"] * BAND_1
    df["upper2"] = df["trend"] * BAND_2
    df["lower1"] = df["trend"] / BAND_1
    df["lower2"] = df["trend"] / BAND_2
    df["ma60"] = df["AdjClose"].rolling(60).mean()
    df["ma20"] = df["AdjClose"].rolling(20).mean()

    latest_row = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) >= 2 else latest_row
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    latest_close = float(latest_row["AdjClose"])
    prev_close = float(prev_row["AdjClose"])
    daily_chg = latest_close - prev_close
    daily_chg_pct = daily_chg / prev_close * 100.0 if prev_close else 0.0
    daily_vol_lots = int(round(float(latest_row["Volume"]) / 1000.0)) if not pd.isna(latest_row["Volume"]) else 0

    bands = {
        "upper2": round(float(latest_row["upper2"]), 2),
        "upper1": round(float(latest_row["upper1"]), 2),
        "trend": round(float(latest_row["trend"]), 2),
        "lower1": round(float(latest_row["lower1"]), 2),
        "lower2": round(float(latest_row["lower2"]), 2),
    }
    distances = {k: calc_pct_dist(latest_close, v) for k, v in bands.items()}
    zone = classify_zone(latest_close, bands)

    ma60_val = float(latest_row["ma60"]) if not pd.isna(latest_row["ma60"]) else None
    ma20_val = float(latest_row["ma20"]) if not pd.isna(latest_row["ma20"]) else None

    # 歷史完整序列 (供互動式圖表繪製)
    history = []
    for idx, row in df.iterrows():
        history.append({
            "date": idx.strftime("%Y-%m-%d"),
            "close": round(float(row["AdjClose"]), 2),
            "trend": round(float(row["trend"]), 2),
            "upper1": round(float(row["upper1"]), 2),
            "upper2": round(float(row["upper2"]), 2),
            "lower1": round(float(row["lower1"]), 2),
            "lower2": round(float(row["lower2"]), 2),
            "ma60": round(float(row["ma60"]), 2) if not pd.isna(row["ma60"]) else None,
            "volume_lots": int(round(float(row["Volume"]) / 1000.0)) if not pd.isna(row["Volume"]) else 0,
        })

    # 最近 20 個交易日明細表
    recent = list(reversed(history[-20:]))

    # 輔助市場指標
    indicators = {
        "taiex": fetch_indicator("^TWII"),
        "tsmc": fetch_indicator("2330.TW"),
        "usdtwd": fetch_indicator("TWD=X"),
        "vix": fetch_indicator("^VIX"),
    }

    now_tw = datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M:%S (TST)")
    annual_growth_pct = (math.exp(slope * 365.25) - 1.0) * 100.0

    latest_payload = {
        "updated_at": now_tw,
        "data_date": latest_date,
        "symbol": "00631L",
        "name": "元大台灣50正2",
        "is_seeded_sample": False,
        "quote": {
            "close": round(latest_close, 2),
            "prev_close": round(prev_close, 2),
            "change": round(daily_chg, 2),
            "change_pct": round(daily_chg_pct, 2),
            "open": round(float(latest_row["Open"]), 2) if not pd.isna(latest_row["Open"]) else None,
            "high": round(float(latest_row["High"]), 2) if not pd.isna(latest_row["High"]) else None,
            "low": round(float(latest_row["Low"]), 2) if not pd.isna(latest_row["Low"]) else None,
            "volume_lots": daily_vol_lots,
            "ma20": round(ma20_val, 2) if ma20_val else None,
            "ma20_dev_pct": calc_pct_dist(latest_close, ma20_val) if ma20_val else None,
            "ma60": round(ma60_val, 2) if ma60_val else None,
            "ma60_dev_pct": calc_pct_dist(latest_close, ma60_val) if ma60_val else None,
        },
        "regression": {
            "base_date": "2022-11-30",
            "x_current": int(latest_row["x"]),
            "sample_count": int(len(df)),
            "intercept": round(float(intercept), 8),
            "slope": round(float(slope), 8),
            "daily_growth_factor": round(math.exp(float(slope)), 6),
            "annualized_growth_pct": round(annual_growth_pct, 2),
            "r_squared": round(r2, 4),
            "bands": bands,
            "distances_pct": distances,
            "zone": zone,
        },
        "indicators": indicators,
        "recent_days": recent,
    }

    (DATA_DIR / "latest.json").write_text(
        json.dumps(latest_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    print(f"[OK] 已更新 {latest_date} 數據：收盤 {latest_close:.2f} 元，趨勢線 {bands['trend']:.2f} 元，R² = {r2:.4f}")


if __name__ == "__main__":
    main()
