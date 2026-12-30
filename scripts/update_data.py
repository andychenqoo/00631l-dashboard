#!/usr/bin/env python3
"""
自動抓取 00631L 還原日線、短線情緒/籌碼指標與中長線總經指標，
計算雙模式動態對數線性回歸 (OLS)：
  1. ai_era: 2022-11-30 起算（預設，AI 週期）
  2. rolling_10y: 最新交易日往前滾動 10 年（保守基準）

並輸出：
  - data/latest.json
  - data/history.json       (ai_era，保留舊版相容性)
  - data/history_10y.json   (rolling_10y)
"""

from __future__ import annotations

import io
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ====== 基本設定 ======
BASE_DATE_AI = pd.Timestamp("2022-11-30")  # ChatGPT 發布日 (x = 0)
TARGET_SYMBOL = "00631L.TW"
BAND_1 = math.sqrt(1.4)  # ≈ 1.1832159566
BAND_2 = 1.4

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TZ_TW = timezone(timedelta(hours=8))

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
}


# ====== 通用工具 ======
def calc_pct_dist(price: float, level: float) -> float:
    return round((price - level) / level * 100.0, 2)


def make_regime(key: str, label: str, color: str, hint: str = "") -> dict[str, str]:
    return {"key": key, "label": label, "color": color, "hint": hint}


def parse_number(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "").replace("%", "").replace("+", "")
    if s in ("", "-", "--", "N/A", "nan", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fetch_close_series(symbol: str, start: str = "2014-10-01") -> pd.DataFrame:
    """從 Yahoo Finance 取得還原日線 OHLCV。"""
    try:
        df = yf.download(
            symbol,
            start=start,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except Exception as exc:
        print(f"[WARN] yfinance 下載 {symbol} 失敗：{exc}")
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Close" not in cols:
        return pd.DataFrame()
    return df[cols].dropna(subset=["Close"])


def heal_split_discontinuity(close: pd.Series) -> pd.Series:
    """
    防護機制：若資料源在 1 拆 22（或任意大比例分割）當日尚未完整回溯還原，
    偵測異常斷層並向後正規化。
    """
    vals = close.astype(float).to_numpy().copy()
    if len(vals) < 2:
        return pd.Series(vals, index=close.index, name=close.name)
    ratios = vals[1:] / vals[:-1]
    for i, r in enumerate(ratios):
        if r < 0.25 or r > 4.0:
            vals[: i + 1] *= r
    return pd.Series(vals, index=close.index, name=close.name)


# ====== 回歸分類與計算 ======
def classify_zone(price: float, bands: dict[str, float]) -> dict[str, str]:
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


def compute_regression_mode(
    full_df: pd.DataFrame,
    base_date: pd.Timestamp,
    mode_key: str,
    label: str,
    desc: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    df = full_df.loc[full_df.index >= base_date].copy()
    if len(df) < 10:
        raise RuntimeError(f"回歸模式 {mode_key} 有效樣本不足：{len(df)}")

    df["x"] = (df.index - base_date).days.astype(float)
    df["ln_y"] = np.log(df["AdjClose"].astype(float))

    slope, intercept = np.polyfit(df["x"].to_numpy(), df["ln_y"].to_numpy(), 1)
    y_hat_ln = intercept + slope * df["x"].to_numpy()
    ss_res = float(np.sum((df["ln_y"].to_numpy() - y_hat_ln) ** 2))
    ss_tot = float(np.sum((df["ln_y"].to_numpy() - np.mean(df["ln_y"].to_numpy())) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    df["trend"] = np.exp(y_hat_ln)
    df["upper1"] = df["trend"] * BAND_1
    df["upper2"] = df["trend"] * BAND_2
    df["lower1"] = df["trend"] / BAND_1
    df["lower2"] = df["trend"] / BAND_2
    df["ma60"] = df["AdjClose"].rolling(60).mean()

    latest_row = df.iloc[-1]
    latest_close = float(latest_row["AdjClose"])
    bands = {
        "upper2": round(float(latest_row["upper2"]), 2),
        "upper1": round(float(latest_row["upper1"]), 2),
        "trend": round(float(latest_row["trend"]), 2),
        "lower1": round(float(latest_row["lower1"]), 2),
        "lower2": round(float(latest_row["lower2"]), 2),
    }
    distances = {k: calc_pct_dist(latest_close, v) for k, v in bands.items()}
    zone = classify_zone(latest_close, bands)
    annual_growth_pct = (math.exp(float(slope) * 365.25) - 1.0) * 100.0

    history: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        vol = row["Volume"] if "Volume" in row else 0
        history.append(
            {
                "date": idx.strftime("%Y-%m-%d"),
                "close": round(float(row["AdjClose"]), 2),
                "trend": round(float(row["trend"]), 2),
                "upper1": round(float(row["upper1"]), 2),
                "upper2": round(float(row["upper2"]), 2),
                "lower1": round(float(row["lower1"]), 2),
                "lower2": round(float(row["lower2"]), 2),
                "ma60": round(float(row["ma60"]), 2) if not pd.isna(row["ma60"]) else None,
                "volume_lots": int(round(float(vol) / 1000.0)) if not pd.isna(vol) else 0,
            }
        )

    summary = {
        "mode": mode_key,
        "label": label,
        "description": desc,
        "base_date": base_date.strftime("%Y-%m-%d"),
        "actual_start_date": df.index[0].strftime("%Y-%m-%d"),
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
        "recent_days": list(reversed(history[-20:])),
    }
    return summary, history


# ====== KD 指標計算 ======
def calc_kd(df: pd.DataFrame, n: int = 9) -> tuple[float | None, float | None, float | None]:
    """計算標準台股 KD(9,3,3) 指標，回傳 (K, D, RSV)。"""
    if df is None or len(df) < n + 2 or not {"High", "Low", "Close"}.issubset(df.columns):
        return None, None, None
    low_n = df["Low"].rolling(n).min()
    high_n = df["High"].rolling(n).max()
    denom = (high_n - low_n).replace(0, np.nan)
    rsv = ((df["Close"] - low_n) / denom * 100.0).clip(0, 100)
    k = 50.0
    d = 50.0
    last_rsv = None
    for val in rsv.dropna():
        last_rsv = float(val)
        k = (2.0 / 3.0) * k + (1.0 / 3.0) * last_rsv
        d = (2.0 / 3.0) * d + (1.0 / 3.0) * k
    if last_rsv is None:
        return None, None, None
    return round(k, 2), round(d, 2), round(last_rsv, 2)


# ====== 經驗值位階判定 ======
def regime_vix(val: float) -> dict[str, str]:
    if val < 15:
        return make_regime("complacent", "過度樂觀", "#f59e0b", "波動極低，留意突發回檔")
    if val < 20:
        return make_regime("normal", "正常偏低", "#60a5fa", "市場情緒平穩")
    if val < 30:
        return make_regime("warn", "警戒升溫", "#f59e0b", "避險需求升高")
    if val < 40:
        return make_regime("fear", "高度恐慌", "#fb923c", "情緒顯著悲觀")
    if val < 50:
        return make_regime("extreme", "極端恐慌", "#10b981", "歷史罕見恐慌買點區")
    return make_regime("extreme", "崩盤級恐慌 (>50)", "#10b981", "極端錯殺訊號")


def regime_ma60_dev(val: float, is_leveraged: bool = False) -> dict[str, str]:
    if is_leveraged:
        if val <= -30:
            return make_regime("extreme_low", "極端恐慌超跌", "#10b981", "<-30% 歷史急殺區")
        if val <= -15:
            return make_regime("low", "超跌區", "#34d399", "-30%~-15%")
        if val <= 15:
            return make_regime("normal", "常態區間", "#60a5fa", "-15%~+15%")
        if val <= 25:
            return make_regime("high", "偏熱區", "#f59e0b", "+15%~+25%")
        return make_regime("extreme_high", "過熱警戒", "#ef4444", ">+25% 追高風險大")
    if val <= -15:
        return make_regime("extreme_low", "弱勢超跌", "#10b981", "<-15%")
    if val <= -5:
        return make_regime("low", "偏弱整理", "#34d399", "-15%~-5%")
    if val <= 10:
        return make_regime("normal", "中性健康", "#60a5fa", "-5%~+10%")
    if val <= 20:
        return make_regime("high", "強勢偏熱", "#f59e0b", "+10%~+20%")
    return make_regime("extreme_high", "正乖離過熱", "#ef4444", ">+20%")


def regime_usdtwd(val: float) -> dict[str, str]:
    if val < 31.0:
        return make_regime("strong", "台幣強勢", "#10b981", "資金偏流入")
    if val < 32.5:
        return make_regime("normal", "常態區間", "#60a5fa", "匯率中性")
    if val < 33.5:
        return make_regime("warn", "台幣偏弱", "#f59e0b", "留意資金外流")
    return make_regime("danger", "貶值警戒", "#ef4444", "外資提款壓力高")


def regime_tnx(val: float) -> dict[str, str]:
    if val < 3.5:
        return make_regime("low", "寬鬆友善", "#10b981", "有利科技股估值")
    if val < 4.5:
        return make_regime("normal", "中性區間", "#60a5fa", "市場可消化")
    if val < 5.0:
        return make_regime("warn", "估值壓力", "#f59e0b", "高利率壓抑成長股")
    return make_regime("danger", "高利率逆風", "#ef4444", ">5% 資金排擠效應強")


def regime_adr_premium(val: float) -> dict[str, str]:
    if val < 0:
        return make_regime("low", "ADR 折價偏冷", "#34d399", "美股端偏保守")
    if val < 5:
        return make_regime("normal", "溫和溢價", "#60a5fa", "0%~5% 常態")
    if val < 15:
        return make_regime("high", "正常強勢", "#60a5fa", "5%~15% 資金偏好")
    return make_regime("warn", "溢價偏高", "#f59e0b", ">15% 留意套利與利多鈍化")


def regime_taiex(chg: float, vol_ratio: float | None) -> dict[str, str]:
    if chg <= -1000:
        return make_regime("extreme_low", "千點崩跌", "#10b981", "單日跌≥1000點恐慌訊號")
    if vol_ratio is not None and vol_ratio >= 1.5 and chg < 0:
        return make_regime("warn", "爆量下殺", "#fb923c", f"量能為20日均量 {vol_ratio:.2f}x")
    if vol_ratio is not None and vol_ratio >= 1.5 and chg >= 0:
        return make_regime("high", "爆量上攻", "#f59e0b", f"量能為20日均量 {vol_ratio:.2f}x")
    return make_regime("normal", "量價常態", "#60a5fa", "無異常爆量急殺")


def regime_kd(daily_k: float | None, monthly_k: float | None) -> dict[str, str]:
    if daily_k is None:
        return make_regime("na", "暫無資料", "#64748b", "")
    if daily_k < 20 and (monthly_k is not None and monthly_k < 25):
        return make_regime("extreme_low", "日/月雙低檔超賣", "#10b981", "極具中長期價值區")
    if daily_k < 20:
        return make_regime("low", "日線超賣 (<20)", "#34d399", "短線醞釀反彈")
    if daily_k > 80 and (monthly_k is not None and monthly_k > 80):
        return make_regime("extreme_high", "日/月雙高檔過熱", "#ef4444", "追價風險偏高")
    if daily_k > 80:
        return make_regime("high", "日線高檔 (>80)", "#f59e0b", "留意震盪拉回")
    return make_regime("normal", "中性區間", "#60a5fa", "20~80 常態")


def regime_futures_oi(net_oi: float) -> dict[str, str]:
    if net_oi > 0:
        return make_regime("bull", "淨多單偏多", "#60a5fa", "外資期貨偏多操作")
    if net_oi >= -30000:
        return make_regime("normal", "溫和避險", "#60a5fa", "0 ~ -3萬口")
    if net_oi >= -60000:
        return make_regime("warn", "空單警戒", "#f59e0b", "-3萬 ~ -6萬口")
    if net_oi >= -80000:
        return make_regime("high", "空單高壓", "#fb923c", "-6萬 ~ -8萬口")
    return make_regime("danger", "極端空單牆", "#ef4444", "逾 8 萬口，反彈易遇壓")


def regime_margin_ratio(ratio: float) -> dict[str, str]:
    if ratio < 130:
        return make_regime("extreme_low", "斷頭清洗尾聲", "#10b981", "<130% 恐慌極值")
    if ratio < 140:
        return make_regime("low", "斷頭警戒 (<140%)", "#34d399", "追繳壓力升溫")
    if ratio <= 160:
        return make_regime("normal", "常態水位", "#60a5fa", "140%~160%")
    return make_regime("warn", "槓桿偏熱", "#f59e0b", ">160% 融資擁擠")


def regime_cnn_fg(score: float) -> dict[str, str]:
    if score < 25:
        return make_regime("extreme_low", "極度恐慌 (<25)", "#10b981", "反向買點觀察區")
    if score < 45:
        return make_regime("low", "恐慌", "#34d399", "25~45")
    if score <= 55:
        return make_regime("normal", "中性", "#60a5fa", "45~55")
    if score <= 75:
        return make_regime("high", "貪婪", "#f59e0b", "55~75")
    return make_regime("extreme_high", "極度貪婪 (>75)", "#ef4444", "留意過熱修正")


def regime_cpi_pce(yoy: float) -> dict[str, str]:
    if yoy <= 2.2:
        return make_regime("low", "達標溫和", "#10b981", "貼近 Fed 2% 目標")
    if yoy <= 3.0:
        return make_regime("normal", "溫和可控", "#60a5fa", "2.2%~3.0%")
    if yoy <= 4.0:
        return make_regime("warn", "通膨黏著", "#f59e0b", "3.0%~4.0%")
    return make_regime("danger", "高通膨壓力", "#ef4444", ">4.0% 限制降息空間")


def regime_fedfunds(rate: float) -> dict[str, str]:
    if rate < 2.5:
        return make_regime("low", "低利率寬鬆", "#10b981", "資金環境友善")
    if rate < 4.0:
        return make_regime("normal", "中性利率", "#60a5fa", "2.5%~4.0%")
    if rate < 5.0:
        return make_regime("warn", "限制性偏高", "#f59e0b", "4.0%~5.0%")
    return make_regime("danger", "高利率緊縮", "#ef4444", "≥5.0% 估值壓力大")


def regime_m2_yoy(yoy: float) -> dict[str, str]:
    if yoy < 0:
        return make_regime("warn", "流動性收縮", "#f59e0b", "YoY < 0%")
    if yoy < 5:
        return make_regime("normal", "溫和擴張", "#60a5fa", "0%~5%")
    if yoy < 10:
        return make_regime("bull", "流動性充沛", "#10b981", "5%~10%")
    return make_regime("high", "資金氾濫", "#f59e0b", ">10% 留意通膨")


def regime_ndc_score(score: float) -> dict[str, str]:
    if score <= 16:
        return make_regime("extreme_low", "藍燈（低迷）", "#10b981", "9~16 分，長線買點")
    if score <= 22:
        return make_regime("low", "黃藍燈（趨弱）", "#34d399", "17~22 分")
    if score <= 31:
        return make_regime("normal", "綠燈（穩定）", "#60a5fa", "23~31 分")
    if score <= 37:
        return make_regime("warn", "黃紅燈（趨熱）", "#f59e0b", "32~37 分")
    return make_regime("danger", "紅燈（熱絡）", "#ef4444", "38~45 分，居高思危")


def regime_buffett(val: float) -> dict[str, str]:
    if val < 100:
        return make_regime("extreme_low", "明顯低估", "#10b981", "<100%")
    if val < 130:
        return make_regime("low", "合理偏低 (<130%)", "#34d399", "對應筆記基準線")
    if val < 160:
        return make_regime("normal", "合理偏高", "#60a5fa", "130%~160%")
    if val < 200:
        return make_regime("warn", "顯著高估", "#f59e0b", "160%~200%")
    return make_regime("danger", "極端高估", "#ef4444", ">200%")


def regime_real_gdp(val: float) -> dict[str, str]:
    if val < 0:
        return make_regime("danger", "經濟萎縮 (<0%)", "#ef4444", "實質 GDP 負成長")
    if val < 1.5:
        return make_regime("warn", "成長放緩", "#f59e0b", "0%~1.5% 低速擴張")
    if val <= 3.0:
        return make_regime("bull", "穩健擴張", "#10b981", "1.5%~3.0% 軟著陸區")
    return make_regime("bull", "強勁擴張", "#10b981", ">3.0% 景氣熱絡")


def regime_growth_yoy(val: float) -> dict[str, str]:
    if val <= -5.0:
        return make_regime("danger", "明顯萎縮", "#ef4444", "YoY ≤ -5%")
    if val < 0:
        return make_regime("warn", "小幅衰退", "#f59e0b", "YoY < 0%")
    if val < 5.0:
        return make_regime("normal", "溫和成長", "#60a5fa", "0%~5%")
    return make_regime("bull", "強勁成長", "#10b981", "YoY ≥ 5%")


def regime_unrate(val: float) -> dict[str, str]:
    if val < 4.0:
        return make_regime("bull", "就業強勁", "#10b981", "<4.0% 緊俏")
    if val <= 4.5:
        return make_regime("normal", "溫和常態", "#60a5fa", "4.0%~4.5%")
    if val <= 5.5:
        return make_regime("warn", "明顯轉弱", "#f59e0b", "4.5%~5.5% 留意內需")
    return make_regime("danger", "高失業壓力", "#ef4444", ">5.5% 衰退風險")


def regime_sahm(val: float) -> dict[str, str]:
    if val >= 0.5:
        return make_regime("danger", "衰退警報 (≥0.5)", "#ef4444", "觸發薩姆規則")
    if val >= 0.3:
        return make_regime("warn", "警戒升溫", "#f59e0b", "0.3~0.5 接近閾值")
    return make_regime("bull", "安全無衰退", "#10b981", "<0.3 勞動市場穩健")


def regime_payems(diff_k: float) -> dict[str, str]:
    if diff_k < 0:
        return make_regime("danger", "就業負成長", "#ef4444", "單月減少")
    if diff_k < 100:
        return make_regime("warn", "新增放緩", "#f59e0b", "0~10 萬人")
    if diff_k <= 250:
        return make_regime("bull", "穩健擴張", "#10b981", "10~25 萬人")
    return make_regime("normal", "強勁但偏熱", "#60a5fa", ">25 萬人留意通膨")


def regime_umcsent(val: float) -> dict[str, str]:
    if val < 60:
        return make_regime("warn", "信心低迷 (<60)", "#f59e0b", "消費趨於保守")
    if val < 75:
        return make_regime("normal", "中性偏弱", "#60a5fa", "60~75")
    if val <= 90:
        return make_regime("bull", "信心穩健", "#10b981", "75~90")
    return make_regime("bull", "樂觀強勁", "#10b981", ">90")


def regime_ppi_yoy(val: float) -> dict[str, str]:
    if val < 0:
        return make_regime("low", "上游通縮", "#34d399", "成本壓力低")
    if val <= 2.5:
        return make_regime("normal", "溫和可控", "#60a5fa", "0%~2.5%")
    if val <= 4.0:
        return make_regime("warn", "成本升溫", "#f59e0b", "2.5%~4.0%")
    return make_regime("danger", "上游通膨壓力", "#ef4444", ">4.0%")


def regime_yield_spread(val: float) -> dict[str, str]:
    if val < -0.5:
        return make_regime("danger", "深度倒掛", "#ef4444", "歷史衰退領先訊號")
    if val < 0:
        return make_regime("warn", "殖利率倒掛", "#f59e0b", "<0% 留意景氣壓力")
    if val <= 1.0:
        return make_regime("normal", "正向平緩", "#60a5fa", "0%~1.0% 正常化")
    return make_regime("bull", "曲線陡峭健康", "#10b981", ">1.0% 擴張環境")


def regime_hy_oas(val: float) -> dict[str, str]:
    if val < 3.5:
        return make_regime("bull", "信用寬鬆", "#10b981", "<3.5% 風險偏好強")
    if val <= 4.5:
        return make_regime("normal", "常態區間", "#60a5fa", "3.5%~4.5%")
    if val <= 6.0:
        return make_regime("warn", "風險升溫", "#f59e0b", "4.5%~6.0% 信用收緊")
    return make_regime("danger", "信用壓力爆表", "#ef4444", ">6.0% 危機警戒")


def regime_ig_oas(val: float) -> dict[str, str]:
    if val < 1.0:
        return make_regime("bull", "信用極佳", "#10b981", "<1.0%")
    if val <= 1.4:
        return make_regime("normal", "正常水位", "#60a5fa", "1.0%~1.4%")
    if val <= 1.8:
        return make_regime("warn", "利差擴大", "#f59e0b", "1.4%~1.8%")
    return make_regime("danger", "企業信用警戒", "#ef4444", ">1.8%")


def regime_fci(val: float) -> dict[str, str]:
    if val < -0.3:
        return make_regime("bull", "金融寬鬆", "#10b981", "<-0.3 資金面友善")
    if val <= 0.0:
        return make_regime("normal", "中性偏鬆", "#60a5fa", "-0.3~0")
    if val <= 0.5:
        return make_regime("warn", "金融轉緊", "#f59e0b", "0~0.5 條件收緊")
    return make_regime("danger", "顯著緊縮", "#ef4444", ">0.5 系統壓力高")


def regime_dxy(val: float) -> dict[str, str]:
    if val < 98:
        return make_regime("bull", "弱勢美元", "#10b981", "有利新興市場與台股")
    if val <= 103:
        return make_regime("normal", "中性區間", "#60a5fa", "98~103")
    if val <= 107:
        return make_regime("warn", "美元偏強", "#f59e0b", "留意資金回流美國")
    return make_regime("danger", "強美元逆風", "#ef4444", ">107 風險資產承壓")


def regime_wti(val: float) -> dict[str, str]:
    if val < 65:
        return make_regime("bull", "低油價友善", "#10b981", "通膨壓力偏低")
    if val <= 85:
        return make_regime("normal", "常態區間", "#60a5fa", "$65~$85")
    if val <= 100:
        return make_regime("warn", "通膨推升警戒", "#f59e0b", "$85~$100")
    return make_regime("danger", "高油價逆風", "#ef4444", ">$100 停滯性通膨風險")


def regime_copper_gold(dev_pct: float) -> dict[str, str]:
    if dev_pct >= 5:
        return make_regime("bull", "景氣偏好擴張", "#10b981", f"較60日均 {dev_pct:+.1f}%")
    if dev_pct <= -5:
        return make_regime("warn", "避險情緒升溫", "#f59e0b", f"較60日均 {dev_pct:+.1f}%")
    return make_regime("normal", "中性平衡", "#60a5fa", f"較60日均 {dev_pct:+.1f}%")


def regime_ma200_dev(val: float) -> dict[str, str]:
    if val < -15:
        return make_regime("extreme_low", "深跌年線下方", "#10b981", "長線安全邊際高")
    if val < 0:
        return make_regime("low", "年線下方", "#34d399", "低於牛熊分界線")
    if val <= 20:
        return make_regime("normal", "年線多頭區", "#60a5fa", "0%~+20% 健康趨勢")
    if val <= 35:
        return make_regime("warn", "年線乖離偏大", "#f59e0b", "+20%~+35% 留意震盪")
    return make_regime("danger", "年線正乖離過熱", "#ef4444", ">+35% 追高風險大")


def regime_icsa(val_k: float) -> dict[str, str]:
    if val_k < 220:
        return make_regime("bull", "就業極強", "#10b981", "<220k 裁員極低")
    if val_k <= 260:
        return make_regime("normal", "常態水位", "#60a5fa", "220k~260k")
    if val_k <= 300:
        return make_regime("warn", "轉弱警戒", "#f59e0b", "260k~300k 留意景氣")
    return make_regime("danger", "衰退警報", "#ef4444", ">300k 失業潮升溫")


def regime_tw_pe(pe: float) -> dict[str, str]:
    if pe < 16:
        return make_regime("bull", "估值偏低", "#10b981", "<16x 長線買點")
    if pe <= 22:
        return make_regime("normal", "合理區間", "#60a5fa", "16x~22x")
    if pe <= 28:
        return make_regime("warn", "估值偏高", "#f59e0b", "22x~28x")
    return make_regime("danger", "估值昂貴", "#ef4444", ">28x 須靠獲利高成長支撐")


# ====== 行情與外部資料抓取 ======
def fetch_indicator(symbol: str, days: int = 180) -> tuple[dict[str, Any] | None, pd.DataFrame]:
    start = (datetime.now(TZ_TW) - timedelta(days=days)).strftime("%Y-%m-%d")
    df = fetch_close_series(symbol, start=start)
    if len(df) < 2:
        return None, df
    last = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2])
    chg = last - prev
    chg_pct = chg / prev * 100.0 if prev else 0.0
    ma60 = float(df["Close"].tail(60).mean()) if len(df) >= 20 else None
    ma60_dev = (last - ma60) / ma60 * 100.0 if ma60 else None
    vol_last = float(df["Volume"].iloc[-1]) if "Volume" in df.columns and not pd.isna(df["Volume"].iloc[-1]) else 0.0
    vol_ma20 = None
    vol_ratio = None
    if "Volume" in df.columns and len(df) >= 21:
        prev_vols = df["Volume"].iloc[-21:-1].dropna()
        if len(prev_vols) >= 10 and prev_vols.mean() > 0:
            vol_ma20 = float(prev_vols.mean())
            if vol_last > 0:
                vol_ratio = round(vol_last / vol_ma20, 2)
    decimals = 4 if symbol == "TWD=X" else 2
    item = {
        "symbol": symbol,
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(last, decimals),
        "prev_close": round(prev, decimals),
        "change": round(chg, decimals),
        "change_pct": round(chg_pct, 2),
        "volume": int(vol_last),
        "vol_ratio_20d": vol_ratio,
        "ma60": round(ma60, 2) if ma60 is not None else None,
        "ma60_dev_pct": round(ma60_dev, 2) if ma60_dev is not None else None,
    }
    return item, df


def fetch_taifex_foreign_oi() -> dict[str, Any] | None:
    """抓取外資臺股期貨（TX）未平倉淨口數：優先 FinMind API，其次期交所 CSV / OpenAPI。"""
    now_tw = datetime.now(TZ_TW)
    finmind_token = os.environ.get("FINMIND_TOKEN", "").strip()
    # 0. FinMind 官方資料 API（需要免費 FINMIND_TOKEN，避免雲端 IP 被期交所阻擋）
    if finmind_token:
        try:
            start_d = (now_tw - timedelta(days=14)).strftime("%Y-%m-%d")
            resp = requests.get(
                "https://api.finmindtrade.com/api/v4/data",
                params={
                    "dataset": "TaiwanFuturesInstitutionalInvestors",
                    "data_id": "TX",
                    "start_date": start_d,
                    "token": finmind_token,
                },
                headers=HTTP_HEADERS,
                timeout=20,
            )
            if resp.status_code == 200:
                payload = resp.json()
                rows = payload.get("data") or []
                foreign_rows = [
                    r for r in rows
                    if "外資" in str(r.get("institutional_investors", ""))
                ]
                if foreign_rows:
                    foreign_rows.sort(key=lambda x: str(x.get("date", "")), reverse=True)
                    row = foreign_rows[0]
                    long_oi = parse_number(row.get("long_open_interest_balance_volume"))
                    short_oi = parse_number(row.get("short_open_interest_balance_volume"))
                    if long_oi is not None and short_oi is not None:
                        net_oi_int = int(round(long_oi - short_oi))
                        return {
                            "symbol": "TAIFEX:TX",
                            "date": str(row.get("date", "")),
                            "close": net_oi_int,
                            "change": None,
                            "change_pct": None,
                            "unit": "口",
                            "source": "FinMind (期交所)",
                            "regime": regime_futures_oi(net_oi_int),
                        }
                else:
                    print(f"[WARN] FinMind TX 外資資料為空：msg={payload.get('msg')}")
            else:
                print(f"[WARN] FinMind API HTTP {resp.status_code}")
        except Exception as exc:
            print(f"[WARN] FinMind 外資期貨淨未平倉抓取失敗：{exc}")
    # 1. 期交所官方 CSV 下載（往前試最多 7 天以跨過假日）
    csv_url = "https://www.taifex.com.tw/cht/3/futContractsDateDown"
    for offset in range(7):
        dt = now_tw - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        qdate = dt.strftime("%Y/%m/%d")
        try:
            resp = requests.post(
                csv_url,
                data={
                    "firstDate": qdate,
                    "lastDate": qdate,
                    "queryStartDate": qdate,
                    "queryEndDate": qdate,
                    "commodityId": "TXF",
                },
                headers={**HTTP_HEADERS, "Referer": "https://www.taifex.com.tw/cht/3/futContractsDate"},
                timeout=20,
            )
            if resp.status_code != 200 or len(resp.content) < 100:
                continue
            text = None
            for enc in ("cp950", "big5", "utf-8-sig", "utf-8"):
                try:
                    decoded = resp.content.decode(enc)
                    if "臺股期貨" in decoded or "TX" in decoded:
                        text = decoded
                        break
                except UnicodeDecodeError:
                    continue
            if not text:
                continue
            df_csv = pd.read_csv(io.StringIO(text))
            df_csv.columns = [str(c).strip() for c in df_csv.columns]
            prod_col = next((c for c in df_csv.columns if "商品" in c), None)
            id_col = next((c for c in df_csv.columns if "身分" in c), None)
            oi_col = next((c for c in df_csv.columns if "多空未平倉口數淨額" in c), None)
            date_col = next((c for c in df_csv.columns if "日期" in c), None)
            if not (prod_col and id_col and oi_col):
                continue
            matched = df_csv[
                df_csv[prod_col].astype(str).str.contains("臺股期貨", na=False)
                & df_csv[id_col].astype(str).str.contains("外資", na=False)
            ]
            if matched.empty:
                continue
            row = matched.iloc[0]
            net_oi = parse_number(row[oi_col])
            if net_oi is None:
                continue
            date_str = str(row[date_col]).strip().replace("/", "-") if date_col else dt.strftime("%Y-%m-%d")
            net_oi_int = int(round(net_oi))
            return {
                "symbol": "TAIFEX:TX",
                "date": date_str,
                "close": net_oi_int,
                "change": None,
                "change_pct": None,
                "unit": "口",
                "source": "期交所 CSV",
                "regime": regime_futures_oi(net_oi_int),
            }
        except Exception as exc:
            print(f"[WARN] 期交所 CSV ({qdate}) 抓取失敗：{exc}")
    # 2. 備援：期交所 OpenAPI JSON
    try:
        url = "https://openapi.taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsByTheDate"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
        if resp.status_code == 200 and resp.text.strip().startswith("["):
            rows = resp.json()
            tx_rows = [
                r for r in rows
                if str(r.get("ContractCode", "") or r.get("商品名稱", "")).strip() in ("TX", "臺股期貨")
                and ("外資" in str(r.get("Item", "") or r.get("身分別", "")) or "Foreign" in str(r.get("Item", "")))
            ]
            if tx_rows:
                tx_rows.sort(key=lambda x: str(x.get("Date", "")), reverse=True)
                row = tx_rows[0]
                date_raw = str(row.get("Date", "")).strip()
                date_str = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:]}" if len(date_raw) == 8 else date_raw
                net_oi = parse_number(
                    row.get("OpenInterest(Net)", row.get("NetOpenInterest", row.get("多空未平倉口數淨額")))
                )
                if net_oi is not None:
                    net_oi_int = int(round(net_oi))
                    return {
                        "symbol": "TAIFEX:TX",
                        "date": date_str,
                        "close": net_oi_int,
                        "change": None,
                        "change_pct": None,
                        "unit": "口",
                        "source": "期交所 OpenAPI",
                        "regime": regime_futures_oi(net_oi_int),
                    }
        else:
            print(f"[WARN] 期交所 OpenAPI 回傳非 JSON（HTTP {resp.status_code}, len={len(resp.text)}）")
    except Exception as exc:
        print(f"[WARN] 期交所外資期貨淨空單 OpenAPI 抓取失敗：{exc}")
    return None


def fetch_twse_spot_inst() -> dict[str, Any] | None:
    """從證交所抓取最近一個交易日三大法人現貨買賣超（億元）。"""
    try:
        url = "https://www.twse.com.tw/rwd/zh/fund/BFI82U?response=json"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if data.get("stat") != "OK" or not data.get("data"):
            return None
        date_raw = str(data.get("date", ""))
        date_str = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:]}" if len(date_raw) == 8 else date_raw
        foreign_net = None
        total_net = None
        for row in data["data"]:
            name = str(row[0]).strip()
            val = parse_number(row[3])
            if val is None:
                continue
            if "外資及陸資(不含外資自營商)" in name:
                foreign_net = round(val / 1e8, 2)
            elif name == "合計":
                total_net = round(val / 1e8, 2)
        if total_net is None:
            return None
        reg = (
            make_regime("bull", "三大法人買超", "#10b981", f"外資 {foreign_net:+.1f} 億" if foreign_net is not None else "")
            if total_net >= 0
            else make_regime("danger", "三大法人賣超", "#ef4444", f"外資 {foreign_net:+.1f} 億" if foreign_net is not None else "")
        )
        return {
            "symbol": "TWSE:BFI82U",
            "date": date_str,
            "close": total_net,
            "foreign_net_b": foreign_net,
            "unit": "億元",
            "source": "證交所",
            "regime": reg,
        }
    except Exception as exc:
        print(f"[WARN] 證交所三大法人買賣超抓取失敗：{exc}")
        return None


def fetch_twse_margin() -> dict[str, Any] | None:
    """從證交所 MI_MARGN 抓取上市融資餘額（億元）。"""
    try:
        url = "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?response=json&selectType=MS"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if data.get("stat") != "OK":
            return None
        date_raw = str(data.get("date", ""))
        date_str = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:]}" if len(date_raw) == 8 else date_raw
        tables = data.get("tables") or []
        summary_rows = []
        for t in tables:
            if "信用交易統計" in str(t.get("title", "")):
                summary_rows = t.get("data") or []
                break
        if not summary_rows:
            return None
        balance_yi = None
        diff_yi = None
        for row in summary_rows:
            name = str(row[0]).strip()
            if "融資金額" in name:
                prev_k = parse_number(row[4])
                curr_k = parse_number(row[5])
                if curr_k is not None:
                    balance_yi = round(curr_k / 1e5, 2)  # 仟元 -> 億元
                if curr_k is not None and prev_k is not None:
                    diff_yi = round((curr_k - prev_k) / 1e5, 2)
                break
        if balance_yi is None:
            return None
        reg = make_regime(
            "normal" if (diff_yi is None or abs(diff_yi) < 50) else ("low" if diff_yi < -50 else "warn"),
            "融資單日劇減" if (diff_yi is not None and diff_yi <= -50) else ("融資急增" if (diff_yi is not None and diff_yi >= 50) else "融資常態"),
            "#10b981" if (diff_yi is not None and diff_yi <= -50) else ("#f59e0b" if (diff_yi is not None and diff_yi >= 50) else "#60a5fa"),
            f"單日 {diff_yi:+.2f} 億" if diff_yi is not None else "",
        )
        return {
            "symbol": "TWSE:MI_MARGN",
            "date": date_str,
            "close": balance_yi,
            "change": diff_yi,
            "unit": "億元",
            "maintenance_ratio": None,
            "source": "證交所",
            "regime": reg,
        }
    except Exception as exc:
        print(f"[WARN] 證交所融資餘額抓取失敗：{exc}")
        return None


def fetch_margin_maintenance_ratio() -> dict[str, float] | None:
    """彈性嘗試抓取大盤融資維持率（修正玩股網正確網址並附含/扣 ETF 嘗試與明確診斷）。"""
    result: dict[str, float] = {}
    diag: list[str] = []

    def try_extract(url: str, key: str, pattern: str) -> None:
        try:
            resp = requests.get(
                url,
                headers={**HTTP_HEADERS, "Referer": "https://www.wantgoo.com/"},
                timeout=10,
            )
            if resp.status_code != 200:
                diag.append(f"{key}:HTTP {resp.status_code}")
                return
            m = re.search(pattern, resp.text)
            if m:
                val = float(m.group(1))
                if 100 <= val <= 250:
                    result[key] = round(val, 2)
                    return
            diag.append(f"{key}:未匹配(len={len(resp.text)})")
        except Exception as exc:
            diag.append(f"{key}:{type(exc).__name__}")

    # 1. Wantgoo 正確路徑：含 ETF & 扣除 ETF
    try_extract(
        "https://www.wantgoo.com/stock/margin-trading/market-price/taiex",
        "total",
        r"([12]\d{2}\.\d{1,2})\s*%",
    )
    try_extract(
        "https://www.wantgoo.com/stock/margin-trading/exclude-etf/taiex",
        "ex_etf",
        r"([12]\d{2}\.\d{1,2})\s*%",
    )
    # 2. MacroMicro 備援
    if "total" not in result:
        try_extract(
            "https://www.macromicro.me/charts/45071/taiwan-margin-maintenance-ratio",
            "total",
            r'"stat"\s*:\s*([12]\d{2}\.\d+)',
        )
    # 3. MoneyDJ 備援
    if "total" not in result:
        try_extract(
            "https://www.moneydj.com/z/zg/zgb/zgb0.djhtm",
            "total",
            r"維持率[^0-9]{0,20}([12]\d{2}\.\d{1,2})",
        )
    if not result:
        print(f"[WARN] 融資維持率皆未抓到（{' | '.join(diag)}）")
        return None
    return result


def fetch_cnn_fear_greed() -> dict[str, Any] | None:
    """彈性嘗試抓取 CNN Fear & Greed Index。"""
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        headers = {**HTTP_HEADERS, "Referer": "https://edition.cnn.com/markets/fear-and-greed"}
        resp = requests.get(url, headers=headers, timeout=12)
        if resp.status_code != 200:
            print(f"[WARN] CNN Fear & Greed 回傳 HTTP {resp.status_code}")
            return None
        data = resp.json()
        fg = data.get("fear_and_greed") or {}
        score = parse_number(fg.get("score"))
        prev = parse_number(fg.get("previous_close"))
        if score is None:
            return None
        score = round(score, 1)
        chg = round(score - prev, 1) if prev is not None else None
        ts_raw = str(fg.get("timestamp", ""))[:10]
        return {
            "symbol": "CNN:FG",
            "date": ts_raw or datetime.now(TZ_TW).strftime("%Y-%m-%d"),
            "close": score,
            "change": chg,
            "rating": fg.get("rating", ""),
            "source": "CNN Markets",
            "regime": regime_cnn_fg(score),
        }
    except Exception as exc:
        print(f"[WARN] CNN Fear & Greed 抓取失敗：{exc}")
        return None


# ====== 中長線總經（FRED 免金鑰 CSV + 彈性來源） ======
def fetch_fred_series(series_id: str, years: int = 3) -> pd.Series:
    cosd = (datetime.now(TZ_TW) - timedelta(days=365 * years)).strftime("%Y-%m-%d")
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if api_key:
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": cosd,
            },
            headers=HTTP_HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        obs = resp.json().get("observations") or []
        dates = []
        vals = []
        for row in obs:
            v = parse_number(row.get("value"))
            if v is not None:
                dates.append(pd.to_datetime(row.get("date")))
                vals.append(v)
        if not dates:
            raise RuntimeError(f"FRED API {series_id} 無有效觀測值")
        return pd.Series(vals, index=dates).sort_index()
    # 無 API Key 時 fallback 到公開 CSV（短 timeout、不重試以免拖慢每日排程）
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={cosd}"
    resp = requests.get(
        url,
        headers={**HTTP_HEADERS, "Cache-Control": "no-cache"},
        timeout=8,
    )
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    return df.dropna(subset=[date_col, val_col]).set_index(date_col)[val_col].sort_index()


def fetch_fred_yoy(series_id: str, label: str, regime_fn) -> dict[str, Any] | None:
    try:
        s = fetch_fred_series(series_id)
        if len(s) < 13:
            return None
        latest_val = float(s.iloc[-1])
        prev_year_val = float(s.iloc[-13])
        yoy = round((latest_val / prev_year_val - 1.0) * 100.0, 2)
        prev_yoy = None
        if len(s) >= 14:
            prev_yoy = round((float(s.iloc[-2]) / float(s.iloc[-14]) - 1.0) * 100.0, 2)
        return {
            "id": series_id,
            "label": label,
            "date": s.index[-1].strftime("%Y-%m-%d"),
            "value": yoy,
            "prev_value": prev_yoy,
            "unit": "%",
            "source": "FRED",
            "regime": regime_fn(yoy),
        }
    except Exception as exc:
        print(f"[WARN] FRED {series_id} 抓取失敗：{exc}")
        return None


def fetch_fred_latest(series_id: str, label: str, unit: str, scale: float = 1.0, regime_fn=None) -> dict[str, Any] | None:
    try:
        s = fetch_fred_series(series_id)
        if s.empty:
            return None
        val = round(float(s.iloc[-1]) * scale, 2)
        prev_val = round(float(s.iloc[-2]) * scale, 2) if len(s) >= 2 else None
        reg = regime_fn(val) if regime_fn else make_regime("normal", "最新觀測", "#60a5fa", "")
        if series_id == "WALCL" and prev_val is not None:
            diff = round(val - prev_val, 3)
            if diff < 0:
                reg = make_regime("warn", "縮表進行中", "#f59e0b", f"週變動 {diff:+.3f} 兆")
            elif diff > 0:
                reg = make_regime("low", "擴表放水", "#10b981", f"週變動 {diff:+.3f} 兆")
            else:
                reg = make_regime("normal", "持平", "#60a5fa", "")
        return {
            "id": series_id,
            "label": label,
            "date": s.index[-1].strftime("%Y-%m-%d"),
            "value": val,
            "prev_value": prev_val,
            "unit": unit,
            "source": "FRED",
            "regime": reg,
        }
    except Exception as exc:
        print(f"[WARN] FRED {series_id} 抓取失敗：{exc}")
        return None


def fetch_fred_mom_diff(series_id: str, label: str, unit: str, regime_fn) -> dict[str, Any] | None:
    """抓取 FRED 序列並計算最新一期較前一期之增減量（如非農就業月增減千人）。"""
    try:
        s = fetch_fred_series(series_id, years=2)
        if len(s) < 2:
            return None
        diff = round(float(s.iloc[-1]) - float(s.iloc[-2]), 1)
        prev_diff = round(float(s.iloc[-2]) - float(s.iloc[-3]), 1) if len(s) >= 3 else None
        return {
            "id": series_id,
            "label": label,
            "date": s.index[-1].strftime("%Y-%m-%d"),
            "value": diff,
            "prev_value": prev_diff,
            "unit": unit,
            "source": "FRED",
            "regime": regime_fn(diff),
        }
    except Exception as exc:
        print(f"[WARN] FRED {series_id} 增減計算失敗：{exc}")
        return None


def fetch_twse_turnover() -> dict[str, Any] | None:
    """從證交所 FMTQIK 抓取真實大盤成交金額（億元）與近 20 日均量比。"""
    try:
        now_tw = datetime.now(TZ_TW)
        cur_ym = now_tw.strftime("%Y%m01")
        prev_dt = now_tw.replace(day=1) - timedelta(days=1)
        prev_ym = prev_dt.strftime("%Y%m01")
        rows: list[list[Any]] = []
        for ym in (prev_ym, cur_ym):
            resp = requests.get(
                f"https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?response=json&date={ym}",
                headers=HTTP_HEADERS,
                timeout=15,
            )
            if resp.status_code == 200:
                j = resp.json()
                if j.get("stat") == "OK" and j.get("data"):
                    rows.extend(j["data"])
        if not rows:
            # 備援 OpenAPI
            resp = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK", headers=HTTP_HEADERS, timeout=15)
            if resp.status_code == 200:
                arr = resp.json()
                if isinstance(arr, list) and arr:
                    last = arr[-1]
                    tv = parse_number(last.get("TradeValue"))
                    dr = str(last.get("Date", "")).strip()
                    if tv is not None:
                        return {
                            "date": dr,
                            "turnover_yi": round(tv / 1e8, 2),
                            "turnover_ratio_20d": None,
                            "source": "證交所 OpenAPI",
                        }
            return None
        parsed: list[tuple[str, float]] = []
        for r in rows:
            # [日期民國, 成交股數, 成交金額, 成交筆數, 發行量加權股價指數, 漲跌點數]
            dr = str(r[0]).strip()
            parts = dr.split("/")
            if len(parts) == 3 and parts[0].isdigit():
                ds = f"{int(parts[0]) + 1911}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
            else:
                ds = dr
            tv = parse_number(r[2])
            if tv is not None and tv > 0:
                parsed.append((ds, tv / 1e8))
        if not parsed:
            return None
        parsed.sort(key=lambda x: x[0])
        latest_date, latest_yi = parsed[-1]
        ratio = None
        if len(parsed) >= 11:
            hist_window = [v for _, v in parsed[-21:-1]]
            avg = sum(hist_window) / len(hist_window)
            if avg > 0:
                ratio = round(latest_yi / avg, 2)
        return {
            "date": latest_date,
            "turnover_yi": round(latest_yi, 2),
            "turnover_ratio_20d": ratio,
            "source": "證交所 FMTQIK",
        }
    except Exception as exc:
        print(f"[WARN] 證交所 FMTQIK 成交金額抓取失敗：{exc}")
        return None


def fetch_twse_valuation() -> dict[str, Any] | None:
    """從證交所 BWIBBU_ALL 抓取台股上市本益比/殖利率中位數與台積電(2330)估值。"""
    try:
        resp = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL",
            headers=HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[WARN] 證交所 BWIBBU_ALL HTTP {resp.status_code}")
            return None
        arr = resp.json()
        if not isinstance(arr, list) or not arr:
            return None
        pes = []
        yields = []
        pbs = []
        tsmc_pe = tsmc_dy = tsmc_pb = None
        date_str = datetime.now(TZ_TW).strftime("%Y-%m-%d")
        for row in arr:
            code = str(row.get("Code", "")).strip()
            pe = parse_number(row.get("PEratio"))
            dy = parse_number(row.get("DividendYield"))
            pb = parse_number(row.get("PBratio"))
            if pe is not None and 0 < pe < 150:
                pes.append(pe)
            if dy is not None and 0 <= dy < 30:
                yields.append(dy)
            if pb is not None and 0 < pb < 30:
                pbs.append(pb)
            if code == "2330":
                tsmc_pe, tsmc_dy, tsmc_pb = pe, dy, pb
                dr = str(row.get("Date", "")).strip()
                if len(dr) == 8 and dr.isdigit():
                    date_str = f"{dr[:4]}-{dr[4:6]}-{dr[6:]}"
                elif len(dr) == 7 and dr.isdigit():
                    date_str = f"{int(dr[:3]) + 1911}-{dr[3:5]}-{dr[5:]}"
        med_pe = round(float(np.median(pes)), 2) if pes else None
        med_dy = round(float(np.median(yields)), 2) if yields else None
        med_pb = round(float(np.median(pbs)), 2) if pbs else None
        main_pe = tsmc_pe if tsmc_pe is not None else med_pe
        if main_pe is None:
            return None
        return {
            "symbol": "TWSE:BWIBBU_ALL",
            "date": date_str,
            "close": round(main_pe, 2),
            "tsmc_pe": round(tsmc_pe, 2) if tsmc_pe is not None else None,
            "tsmc_yield": round(tsmc_dy, 2) if tsmc_dy is not None else None,
            "tsmc_pb": round(tsmc_pb, 2) if tsmc_pb is not None else None,
            "market_median_pe": med_pe,
            "market_median_yield": med_dy,
            "market_median_pb": med_pb,
            "unit": "x",
            "source": "證交所 BWIBBU_ALL",
            "regime": regime_tw_pe(main_pe),
        }
    except Exception as exc:
        print(f"[WARN] 證交所估值 BWIBBU_ALL 抓取失敗：{exc}")
        return None


def fetch_ndc_business_light() -> dict[str, Any] | None:
    """從主計總處總體統計資料庫 (nstatdb.dgbas.gov.tw, funid=A120101010) 匿名 JSON API 抓取景氣對策信號分數。"""
    now_roc = datetime.now(TZ_TW).year - 1911
    ym_start = f"{now_roc - 1}01"
    ym_end = f"{now_roc}12"
    url = (
        f"https://nstatdb.dgbas.gov.tw/dgbasAll/webMain.aspx?"
        f"sys=220&ym={ym_start}&ymt={ym_end}&kind=21&funid=A120101010&cycle=1&outmode=8&utf=1"
        f"&type=1&fldlst={'1' * 20}"
    )
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        j = resp.json()
        colh = (j.get("colh") or [[]])[0]
        org = j.get("orgdata") or []
        if not colh or not org:
            print("[WARN] 主計總處 A120101010 回傳欄位為空")
            return None
        target_idx = None
        for idx, cname in enumerate(colh):
            cs = str(cname)
            if "對策信號" in cs and "分數" in cs:
                target_idx = idx
                break
        if target_idx is None:
            for idx, cname in enumerate(colh):
                cs = str(cname)
                if "對策信號" in cs or "綜合判斷分數" in cs:
                    target_idx = idx
                    break
        if target_idx is None:
            print(f"[WARN] 主計總處 A120101010 未找到對策信號欄位：{colh}")
            return None

        if len(org) == len(colh) and isinstance(org[target_idx], list):
            series_vals = org[target_idx]
        elif len(org) > 0 and isinstance(org[0], list) and len(org[0]) == len(colh):
            series_vals = [r[target_idx] for r in org]
        else:
            print("[WARN] 主計總處 A120101010 orgdata 維度無法解析")
            return None

        # 取得日期序列（優先使用 row / rowhead，否則由 ymf 依月遞增推算）
        date_labels: list[str] = []
        raw_rows = j.get("row") or j.get("rowhead") or []
        if isinstance(raw_rows, list) and raw_rows:
            if isinstance(raw_rows[0], list):
                flat = raw_rows[0]
            else:
                flat = raw_rows
            for rv in flat:
                rs = str(rv)
                m = re.search(r"(\d{2,4})年(\d{1,2})月", rs)
                if m:
                    yy = int(m.group(1))
                    if yy < 200:
                        yy += 1911
                    date_labels.append(f"{yy}-{m.group(2).zfill(2)}")
        ymf = str(j.get("ymf") or "")

        for i in range(len(series_vals) - 1, -1, -1):
            sc = parse_number(series_vals[i])
            if sc is not None and 9 <= sc <= 45:
                date_str = date_labels[i] if i < len(date_labels) else ""
                if not date_str and len(ymf) >= 5 and ymf.isdigit():
                    start_roc_y = int(ymf[:-2])
                    start_m = int(ymf[-2:])
                    total_m = (start_roc_y + 1911) * 12 + (start_m - 1) + i
                    date_str = f"{total_m // 12}-{str(total_m % 12 + 1).zfill(2)}"
                return {
                    "id": "DGBAS:A120101010",
                    "label": "國發會景氣燈號",
                    "date": date_str,
                    "value": int(round(sc)),
                    "unit": "分",
                    "source": "主計總處 (A120101010)",
                    "regime": regime_ndc_score(sc),
                }
        print("[WARN] 主計總處 A120101010 無有效景氣燈號分數")
        return None
    except Exception as exc:
        print(f"[WARN] 主計總處景氣燈號抓取失敗：{exc}")
        return None


def fetch_naaim_exposure() -> dict[str, Any] | None:
    """彈性嘗試從 NAAIM 官網抓取機構經理人股市暴露指數（每週更新）。"""
    try:
        resp = requests.get(
            "https://www.naaim.org/programs/naaim-exposure-index/",
            headers=HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[WARN] NAAIM 回傳 HTTP {resp.status_code}")
            return None
        # 嘗試從 HTML 表格解析最近一筆日期與數值
        m = re.search(
            r"(\d{2}/\d{2}/\d{4})\s*</td>\s*<td[^>]*>\s*(-?\d{1,3}(?:\.\d+)?)",
            resp.text,
            re.IGNORECASE,
        )
        if not m:
            m = re.search(r"(\d{4}-\d{2}-\d{2})[^0-9-]{1,40}(-?\d{1,3}\.\d{1,2})", resp.text)
        if not m:
            print("[WARN] NAAIM 頁面未匹配到數值格式")
            return None
        date_raw, val_raw = m.group(1), m.group(2)
        val = round(float(val_raw), 2)
        if val < -200 or val > 250:
            return None
        if "/" in date_raw:
            mm, dd, yyyy = date_raw.split("/")
            date_str = f"{yyyy}-{mm}-{dd}"
        else:
            date_str = date_raw
        if val < 25:
            reg = make_regime("extreme_low", "極低水位 (<25)", "#10b981", "機構高度防禦，具反彈潛力")
        elif val < 50:
            reg = make_regime("low", "偏低防禦", "#34d399", "25~50，機構部位保守")
        elif val <= 80:
            reg = make_regime("normal", "中性配置", "#60a5fa", "50~80，常態水位")
        elif val <= 100:
            reg = make_regime("high", "偏多樂觀", "#f59e0b", "80~100，倉位偏滿")
        else:
            reg = make_regime("extreme_high", "槓桿過熱 (>100)", "#ef4444", "機構加槓桿做多，留意回檔")
        return {
            "id": "NAAIM",
            "label": "NAAIM 機構暴露指數",
            "date": date_str,
            "value": val,
            "unit": "",
            "source": "NAAIM",
            "regime": reg,
        }
    except Exception as exc:
        print(f"[WARN] NAAIM 抓取失敗：{exc}")
        return None


def fetch_nsf_watch() -> dict[str, Any] | None:
    """透過 Google News RSS 僅偵測近 7 日『國安基金』重大授權 / 退場新聞。"""
    try:
        import xml.etree.ElementTree as ET
        from email.utils import parsedate_to_datetime

        url = "https://news.google.com/rss/search?q=%E5%9C%8B%E5%AE%89%E5%9F%BA%E9%87%91+%28%E6%8E%88%E6%AC%8A+OR+%E6%AD%A3%E5%BC%8F%E9%80%B2%E5%A0%B4+OR+%E5%95%9F%E5%8B%95%E8%AD%B7%E7%9B%A4+OR+%E6%B1%BA%E8%AD%B0%E9%80%80%E5%A0%B4+OR+%E5%81%9C%E6%AD%A2%E8%AD%B7%E7%9B%A4+OR+%E5%AE%A3%E5%B8%83%E9%80%80%E5%A0%B4%29&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=12)
        if resp.status_code != 200:
            return None
        root = ET.fromstring(resp.content)
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        in_market = 0
        exit_cnt = 0
        latest_title = ""
        latest_date = ""
        for item in root.findall("./channel/item")[:15]:
            title = (item.findtext("title") or "").strip()
            if "國安基金" not in title:
                continue
            pub_raw = item.findtext("pubDate") or ""
            try:
                pub_dt = parsedate_to_datetime(pub_raw)
                if pub_dt < cutoff:
                    continue
                dt_str = pub_dt.astimezone(TZ_TW).strftime("%Y-%m-%d")
            except Exception:
                continue
            hit_in = any(w in title for w in ("授權", "正式進場", "啟動護盤"))
            hit_exit = any(w in title for w in ("決議退場", "停止護盤", "宣布退場"))
            if not (hit_in or hit_exit):
                continue
            if not latest_title:
                latest_title = title.split(" - ")[0][:36]
                latest_date = dt_str
            if hit_in:
                in_market += 1
            if hit_exit:
                exit_cnt += 1
        if in_market == 0 and exit_cnt == 0:
            return {
                "id": "NSF:RSS7D",
                "label": "國安基金動態（近 7 日重大授權/退場）",
                "date": datetime.now(TZ_TW).strftime("%Y-%m-%d"),
                "value": 0,
                "headline": "近 7 日無重大授權或退場公告",
                "unit": "",
                "source": "Google News RSS",
                "regime": make_regime("normal", "近7日無動態", "#60a5fa", "僅偵測重大授權 / 退場"),
            }
        if in_market >= exit_cnt:
            return {
                "id": "NSF:RSS7D",
                "label": "國安基金動態（近 7 日重大授權/退場）",
                "date": latest_date,
                "value": in_market,
                "headline": latest_title,
                "unit": "則",
                "source": "Google News RSS",
                "regime": make_regime("bull", "重大授權/進場", "#10b981", latest_title),
            }
        return {
            "id": "NSF:RSS7D",
            "label": "國安基金動態（近 7 日重大授權/退場）",
            "date": latest_date,
            "value": exit_cnt,
            "headline": latest_title,
            "unit": "則",
            "source": "Google News RSS",
            "regime": make_regime("warn", "重大退場公告", "#f59e0b", latest_title),
        }
    except Exception as exc:
        print(f"[WARN] 國安基金 RSS 偵測失敗：{exc}")
        return None


def fetch_buffett_indicator() -> dict[str, Any] | None:
    """直接以 FRED Corporate Equities (NCBEILQ027S) / GDP 估算美股巴菲特指數。"""
    try:
        w = fetch_fred_series("NCBEILQ027S", years=3)  # Corporate Equities (Millions)
        gdp = fetch_fred_series("GDP", years=3)  # Billions
        if not w.empty and not gdp.empty:
            ratio = round((float(w.iloc[-1]) / 1000.0) / float(gdp.iloc[-1]) * 100.0, 1)
            return {
                "id": "BUFFETT_EST",
                "label": "巴菲特指數 (美股/GDP 估算)",
                "date": w.index[-1].strftime("%Y-%m-%d"),
                "value": ratio,
                "unit": "%",
                "source": "FRED 估算",
                "regime": regime_buffett(ratio),
            }
    except Exception as exc:
        print(f"[WARN] 巴菲特指數估算失敗：{exc}")
    return None


def fetch_aaii_sentiment() -> dict[str, Any] | None:
    """彈性嘗試抓取 AAII 散戶多空比。"""
    try:
        url = "https://www.aaii.com/sentimentsurvey/sent_results"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=12)
        if resp.status_code != 200:
            return None
        matches = re.findall(r"(\d{1,2}\.\d)%", resp.text)
        if len(matches) >= 3:
            bull, neutral, bear = float(matches[0]), float(matches[1]), float(matches[2])
            spread = round(bull - bear, 1)
            reg = (
                make_regime("extreme_low", "極度悲觀", "#10b981", f"多 {bull}% / 空 {bear}%")
                if spread <= -20
                else (
                    make_regime("extreme_high", "極度樂觀", "#ef4444", f"多 {bull}% / 空 {bear}%")
                    if spread >= 25
                    else make_regime("normal", "中性", "#60a5fa", f"多 {bull}% / 空 {bear}%")
                )
            )
            return {
                "id": "AAII",
                "label": "AAII 散戶多空差",
                "date": datetime.now(TZ_TW).strftime("%Y-%m-%d"),
                "value": spread,
                "unit": "%",
                "source": "AAII",
                "regime": reg,
            }
    except Exception as exc:
        print(f"[WARN] AAII 抓取失敗：{exc}")
    return None


def patch_etf_recent_bars_from_twse(df: pd.DataFrame, stock_no: str = "00631L") -> pd.DataFrame:
    """
    補齊 Yahoo Finance 偶爾漏抓的台股 ETF 近月日線（如 2026-12-29 缺漏），
    優先使用證交所官方 STOCK_DAY，並支援 FinMind TaiwanStockPrice 備援。
    保留 Yahoo 當日盤中/收盤較新的列，僅補缺漏日與修正已收盤的舊交易日。
    """
    if df.empty:
        return df
    now_tw = datetime.now(TZ_TW)
    cur_ym = now_tw.strftime("%Y%m01")
    prev_ym = (now_tw.replace(day=1) - timedelta(days=1)).strftime("%Y%m01")
    ref_close = float(df["Close"].iloc[-1])
    patched_rows: dict[pd.Timestamp, dict[str, float]] = {}

    # 1. 證交所官方 STOCK_DAY（免金鑰、近 2 個月）
    for ym in (prev_ym, cur_ym):
        try:
            resp = requests.get(
                f"https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?response=json&date={ym}&stockNo={stock_no}",
                headers=HTTP_HEADERS,
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            j = resp.json()
            if j.get("stat") != "OK" or not j.get("data"):
                continue
            for r in j["data"]:
                # [日期, 成交股數, 成交金額, 開盤價, 最高價, 最低價, 收盤價, 漲跌價差, 成交筆數]
                dr = str(r[0]).strip()
                parts = dr.split("/")
                if len(parts) != 3 or not parts[0].isdigit():
                    continue
                ts = pd.Timestamp(f"{int(parts[0]) + 1911}-{parts[1].zfill(2)}-{parts[2].zfill(2)}")
                o = parse_number(r[3])
                h = parse_number(r[4])
                lo = parse_number(r[5])
                c = parse_number(r[6])
                vol = parse_number(r[1])
                if c is None or c <= 0:
                    continue
                # 防護：避免未還原分割比例造成跳空
                if ref_close > 0 and not (0.5 <= c / ref_close <= 2.0):
                    continue
                patched_rows[ts] = {
                    "Open": o if o is not None else c,
                    "High": h if h is not None else c,
                    "Low": lo if lo is not None else c,
                    "Close": c,
                    "Volume": vol if vol is not None else 0.0,
                }
        except Exception as exc:
            print(f"[WARN] TWSE STOCK_DAY ({ym}) 補齊失敗：{exc}")

    # 2. 若證交所無資料，備援 FinMind TaiwanStockPrice
    if not patched_rows:
        fm_token = os.environ.get("FINMIND_TOKEN", "").strip()
        if fm_token:
            try:
                start_d = (now_tw - timedelta(days=45)).strftime("%Y-%m-%d")
                resp = requests.get(
                    "https://api.finmindtrade.com/api/v4/data",
                    params={
                        "dataset": "TaiwanStockPrice",
                        "data_id": stock_no,
                        "start_date": start_d,
                        "token": fm_token,
                    },
                    headers=HTTP_HEADERS,
                    timeout=15,
                )
                if resp.status_code == 200:
                    for r in resp.json().get("data") or []:
                        ts = pd.Timestamp(str(r.get("date")))
                        c = parse_number(r.get("close"))
                        if c is None or c <= 0:
                            continue
                        if ref_close > 0 and not (0.5 <= c / ref_close <= 2.0):
                            continue
                        patched_rows[ts] = {
                            "Open": parse_number(r.get("open")) or c,
                            "High": parse_number(r.get("max")) or c,
                            "Low": parse_number(r.get("min")) or c,
                            "Close": c,
                            "Volume": parse_number(r.get("Trading_Volume")) or 0.0,
                        }
            except Exception as exc:
                print(f"[WARN] FinMind TaiwanStockPrice 補齊失敗：{exc}")

    if not patched_rows:
        return df

    added = 0
    out = df.copy()
    for ts, row_data in patched_rows.items():
        if ts not in out.index:
            out.loc[ts] = row_data
            added += 1
        else:
            # 證交所官方收盤已出時，覆寫確保 OHLCV 與官方一致
            out.loc[ts, ["Open", "High", "Low", "Close", "Volume"]] = [
                row_data["Open"],
                row_data["High"],
                row_data["Low"],
                row_data["Close"],
                row_data["Volume"],
            ]
    out = out.sort_index()
    if added > 0:
        print(f"[INFO] 已從證交所/FinMind 補齊 {stock_no} 缺漏交易日：{added} 筆")
    return out


def main() -> None:
    # 1. 抓取 00631L.TW 完整歷史（自 2014 上市起），並以證交所官方近兩月日線補齊缺漏交易日
    df = fetch_close_series(TARGET_SYMBOL, start="2014-10-01")
    if df.empty:
        raise RuntimeError(f"無法從 Yahoo Finance 取得 {TARGET_SYMBOL} 歷史資料")

    raw_close = df["Close"].copy()
    df["Close"] = heal_split_discontinuity(raw_close)
    df = patch_etf_recent_bars_from_twse(df, "00631L")
    df["AdjClose"] = heal_split_discontinuity(df["Close"])
    df["ma60"] = df["AdjClose"].rolling(60).mean()
    df["ma20"] = df["AdjClose"].rolling(20).mean()

    latest_row = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) >= 2 else latest_row
    latest_ts = df.index[-1]
    prev_ts = df.index[-2] if len(df) >= 2 else latest_ts
    latest_date = latest_ts.strftime("%Y-%m-%d")
    prev_date = prev_ts.strftime("%Y-%m-%d")
    latest_close = float(latest_row["AdjClose"])
    prev_close = float(prev_row["AdjClose"])
    daily_chg = latest_close - prev_close
    daily_chg_pct = daily_chg / prev_close * 100.0 if prev_close else 0.0
    daily_vol_lots = int(round(float(latest_row["Volume"]) / 1000.0)) if not pd.isna(latest_row["Volume"]) else 0
    ma60_val = float(latest_row["ma60"]) if not pd.isna(latest_row["ma60"]) else None
    ma20_val = float(latest_row["ma20"]) if not pd.isna(latest_row["ma20"]) else None
    ma60_dev = calc_pct_dist(latest_close, ma60_val) if ma60_val else None

    # 2. 雙模式對數線性回歸
    rolling_10y_start = latest_ts - pd.DateOffset(years=10)
    reg_ai, hist_ai = compute_regression_mode(
        df,
        BASE_DATE_AI,
        "ai_era",
        "2022/11 起算（預設・AI 週期）",
        "自 2022-11-30（ChatGPT 發布日）起算之動態 OLS 對數線性回歸。",
    )
    reg_10y, hist_10y = compute_regression_mode(
        df,
        rolling_10y_start,
        "rolling_10y",
        "近 10 年滾動（保守基準）",
        f"自最新交易日前推 10 年（{rolling_10y_start.strftime('%Y-%m-%d')}）起算，納入完整多空循環之保守軌道。",
    )

    # 3. 市場與情緒指標（含經驗值位階）
    taiex_long_df = fetch_close_series("^TWII", start="2014-10-01")
    taiex, taiex_df = fetch_indicator("^TWII", days=750)
    if not taiex_long_df.empty:
        taiex_df = taiex_long_df
    tsmc, _ = fetch_indicator("2330.TW", days=160)
    tsm_adr, _ = fetch_indicator("TSM", days=160)
    usdtwd, _ = fetch_indicator("TWD=X", days=160)
    vix, _ = fetch_indicator("^VIX", days=160)
    sox, _ = fetch_indicator("^SOX", days=160)
    tnx, _ = fetch_indicator("^TNX", days=160)
    dxy, _ = fetch_indicator("DX-Y.NYB", days=160)
    ndx, _ = fetch_indicator("^NDX", days=160)
    nvda, _ = fetch_indicator("NVDA", days=160)
    wti, _ = fetch_indicator("CL=F", days=160)
    _, hg_df = fetch_indicator("HG=F", days=160)
    _, gc_df = fetch_indicator("GC=F", days=160)

    # 證交所真實上市成交金額（FMTQIK），取代 Yahoo ^TWII 常出現 Volume=0
    twse_tv = fetch_twse_turnover()
    if taiex and twse_tv:
        taiex["turnover_yi"] = twse_tv["turnover_yi"]
        taiex["turnover_date"] = twse_tv["date"]
        if twse_tv.get("turnover_ratio_20d") is not None:
            taiex["vol_ratio_20d"] = twse_tv["turnover_ratio_20d"]

    if taiex:
        vr_t = taiex.get("vol_ratio_20d")
        cp_t = taiex.get("change_pct", 0.0)
        is_shrink_drop = (vr_t is not None and cp_t <= -1.5 and vr_t <= 0.75)
        taiex["shrink_drop"] = is_shrink_drop
        if is_shrink_drop:
            taiex["regime"] = make_regime("low", "指崩量縮觸發", "#34d399", f"跌 {cp_t:.2f}% 且量比 {vr_t:.2f}x")
        else:
            taiex["regime"] = regime_taiex(taiex["change"], vr_t)
    if tsmc:
        tsmc["regime"] = (
            regime_ma60_dev(tsmc["ma60_dev_pct"])
            if tsmc.get("ma60_dev_pct") is not None
            else make_regime("normal", "觀察中", "#60a5fa", "")
        )
    if usdtwd:
        usdtwd["regime"] = regime_usdtwd(usdtwd["close"])
    if vix:
        vix["regime"] = regime_vix(vix["close"])
    if sox:
        sox["regime"] = (
            regime_ma60_dev(sox["ma60_dev_pct"])
            if sox.get("ma60_dev_pct") is not None
            else make_regime("normal", "觀察中", "#60a5fa", "")
        )
    if tnx:
        tnx["regime"] = regime_tnx(tnx["close"])
    if dxy:
        dxy["regime"] = regime_dxy(dxy["close"])
    if ndx:
        ndx["regime"] = (
            regime_ma60_dev(ndx["ma60_dev_pct"])
            if ndx.get("ma60_dev_pct") is not None
            else make_regime("normal", "觀察中", "#60a5fa", "")
        )
    if nvda:
        nvda["regime"] = (
            regime_ma60_dev(nvda["ma60_dev_pct"])
            if nvda.get("ma60_dev_pct") is not None
            else make_regime("normal", "觀察中", "#60a5fa", "")
        )
    if wti:
        wti["regime"] = regime_wti(wti["close"])

    # 銅金比 (HG=F / GC=F × 1000)
    copper_gold = None
    if hg_df is not None and not hg_df.empty and gc_df is not None and not gc_df.empty:
        cg = pd.concat([hg_df["Close"].rename("hg"), gc_df["Close"].rename("gc")], axis=1).dropna()
        if len(cg) >= 20:
            ratio_s = (cg["hg"] / cg["gc"]) * 1000.0
            last_r = float(ratio_s.iloc[-1])
            ma60_r = float(ratio_s.tail(60).mean())
            dev_r = (last_r - ma60_r) / ma60_r * 100.0 if ma60_r else 0.0
            copper_gold = {
                "symbol": "HG/GC*1000",
                "date": cg.index[-1].strftime("%Y-%m-%d"),
                "close": round(last_r, 3),
                "ma60": round(ma60_r, 3),
                "ma60_dev_pct": round(dev_r, 2),
                "hg_close": round(float(cg["hg"].iloc[-1]), 3),
                "gc_close": round(float(cg["gc"].iloc[-1]), 1),
                "unit": "",
                "regime": regime_copper_gold(dev_r),
            }

    # 台積電 ADR 溢價率
    tsmc_adr_premium = None
    if tsm_adr and tsmc and usdtwd and tsmc["close"] > 0:
        adr_twd = tsm_adr["close"] * usdtwd["close"] / 5.0
        prem = round((adr_twd / tsmc["close"] - 1.0) * 100.0, 2)
        tsmc_adr_premium = {
            "symbol": "TSM vs 2330",
            "date": tsm_adr["date"],
            "close": prem,
            "adr_usd": tsm_adr["close"],
            "adr_twd": round(adr_twd, 2),
            "tw_close": tsmc["close"],
            "change": tsm_adr["change_pct"],
            "change_pct": tsm_adr["change_pct"],
            "unit": "%",
            "regime": regime_adr_premium(prem),
        }

    # 大盤日 / 月 KD(9,3,3)
    taiex_kd = None
    if taiex_df is not None and len(taiex_df) >= 20:
        dk, dd, _ = calc_kd(taiex_df, 9)
        m_df = taiex_df.resample("ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        mk, md, _ = calc_kd(m_df, 9)
        taiex_kd = {
            "symbol": "^TWII KD(9,3,3)",
            "date": taiex_df.index[-1].strftime("%Y-%m-%d"),
            "close": dk,
            "daily_k": dk,
            "daily_d": dd,
            "monthly_k": mk,
            "monthly_d": md,
            "regime": regime_kd(dk, mk),
        }

    # 00631L 季線乖離率卡
    etf_ma60_card = {
        "symbol": "00631L 60MA",
        "date": latest_date,
        "close": ma60_dev,
        "ma60": round(ma60_val, 2) if ma60_val else None,
        "unit": "%",
        "regime": (
            regime_ma60_dev(ma60_dev, is_leveraged=True)
            if ma60_dev is not None
            else make_regime("na", "待更新", "#64748b", "")
        ),
    }

    # 大盤五年線 (1200MA) / 十年線 (2400MA)
    taiex_ma5y_10y = None
    if taiex_df is not None and len(taiex_df) >= 1200:
        t_close = float(taiex_df["Close"].iloc[-1])
        ma5y = float(taiex_df["Close"].tail(1200).mean())
        ma10y = float(taiex_df["Close"].tail(2400).mean()) if len(taiex_df) >= 2400 else None
        dist_5y = calc_pct_dist(t_close, ma5y)
        dist_10y = calc_pct_dist(t_close, ma10y) if ma10y else None
        if ma10y and t_close < ma10y:
            ma_reg = make_regime("extreme_low", "跌破十年線", "#10b981", "歷史極端長線買點區")
        elif t_close < ma5y:
            ma_reg = make_regime("low", "跌破五年線", "#34d399", "長線安全邊際區")
        elif dist_5y > 40:
            ma_reg = make_regime("high", "大幅高於五年線", "#f59e0b", f"距五年線 {dist_5y:+.1f}%")
        else:
            ma_reg = make_regime("normal", "五年線上方", "#60a5fa", f"距五年線 {dist_5y:+.1f}%")
        taiex_ma5y_10y = {
            "symbol": "^TWII 5Y/10Y",
            "date": taiex_df.index[-1].strftime("%Y-%m-%d"),
            "close": dist_5y,
            "ma5y": round(ma5y, 0),
            "ma10y": round(ma10y, 0) if ma10y else None,
            "dist_5y_pct": dist_5y,
            "dist_10y_pct": dist_10y,
            "unit": "%",
            "regime": ma_reg,
        }

    # 00631L 本身爆量倍數（對 20 日均量）
    etf_vol_ratio_val = None
    if "Volume" in df.columns and len(df) >= 21:
        prev_v = df["Volume"].iloc[-21:-1].dropna()
        cur_v = float(latest_row["Volume"]) if not pd.isna(latest_row["Volume"]) else 0.0
        if len(prev_v) >= 10 and prev_v.mean() > 0 and cur_v > 0:
            etf_vol_ratio_val = round(cur_v / float(prev_v.mean()), 2)
    etf_vol_reg = make_regime("na", "待更新", "#64748b", "")
    if etf_vol_ratio_val is not None:
        if etf_vol_ratio_val >= 2.0 and daily_chg_pct < 0:
            etf_vol_reg = make_regime("extreme_low", "爆量急殺 (≥2x)", "#10b981", "恐慌換手爆量觀察破底翻")
        elif etf_vol_ratio_val >= 2.0:
            etf_vol_reg = make_regime("high", "爆量急漲 (≥2x)", "#f59e0b", "短線資金過度集中")
        elif etf_vol_ratio_val >= 1.5:
            etf_vol_reg = make_regime("warn", "明顯放量 (≥1.5x)", "#fb923c", "留意多空表態")
        elif etf_vol_ratio_val <= 0.7:
            etf_vol_reg = make_regime("low", "量能萎縮 (≤0.7x)", "#34d399", "觀望氣息濃厚")
        else:
            etf_vol_reg = make_regime("normal", "量能常態", "#60a5fa", "0.7x~1.5x 均量區間")
    etf_vol_ratio_card = {
        "symbol": "00631L Vol/MA20",
        "date": latest_date,
        "close": etf_vol_ratio_val,
        "volume_lots": daily_vol_lots,
        "unit": "x",
        "regime": etf_vol_reg,
    }

    # 指崩量縮（加權單日跌 ≤ -1.5% 且量比 ≤ 0.75x）
    taiex_shrink_drop = None
    if taiex:
        vr = taiex.get("vol_ratio_20d")
        cp = taiex.get("change_pct", 0.0)
        is_shrink_drop = (vr is not None and cp <= -1.5 and vr <= 0.75)
        if is_shrink_drop:
            sd_reg = make_regime("low", "指崩量縮觸發", "#34d399", f"跌 {cp:.2f}% 且量比 {vr:.2f}x")
        elif cp <= -1.5 and vr is not None and vr >= 1.5:
            sd_reg = make_regime("extreme_low", "爆量下殺", "#10b981", f"跌 {cp:.2f}% 且量比 {vr:.2f}x")
        else:
            sd_reg = make_regime("normal", "未觸發", "#60a5fa", "常態震盪區")
        taiex_shrink_drop = {
            "symbol": "TWII ShrinkDrop",
            "date": taiex["date"],
            "close": vr,
            "change_pct": cp,
            "triggered": is_shrink_drop,
            "unit": "x",
            "regime": sd_reg,
        }

    # 00631L & 大盤 200MA 年線乖離率
    etf_ma200_val = float(df["AdjClose"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else None
    etf_ma200_dev = calc_pct_dist(latest_close, etf_ma200_val) if etf_ma200_val else None
    taiex_ma200_val = float(taiex_df["Close"].rolling(200).mean().iloc[-1]) if (taiex_df is not None and len(taiex_df) >= 200) else None
    taiex_ma200_dev = calc_pct_dist(float(taiex_df["Close"].iloc[-1]), taiex_ma200_val) if taiex_ma200_val else None
    ma200_dev_card = {
        "symbol": "200MA",
        "date": latest_date,
        "close": etf_ma200_dev,
        "etf_ma200": round(etf_ma200_val, 2) if etf_ma200_val else None,
        "taiex_ma200": round(taiex_ma200_val, 0) if taiex_ma200_val else None,
        "taiex_ma200_dev_pct": taiex_ma200_dev,
        "unit": "%",
        "regime": regime_ma200_dev(etf_ma200_dev) if etf_ma200_dev is not None else make_regime("na", "待更新", "#64748b", ""),
    }

    # 官方 / 彈性外部指標
    tw_futures_oi = fetch_taifex_foreign_oi()
    tw_inst_spot = fetch_twse_spot_inst()
    tw_valuation = fetch_twse_valuation()
    margin = fetch_twse_margin()
    if margin:
        mr_info = fetch_margin_maintenance_ratio()
        if mr_info:
            if "total" in mr_info:
                margin["maintenance_ratio"] = mr_info["total"]
                margin["regime"] = regime_margin_ratio(mr_info["total"])
            if "ex_etf" in mr_info:
                margin["maintenance_ratio_ex_etf"] = mr_info["ex_etf"]
    cnn_fg = fetch_cnn_fear_greed()

    indicators = {
        "taiex": taiex,
        "tsmc": tsmc,
        "usdtwd": usdtwd,
        "vix": vix,
        "etf_ma60_dev": etf_ma60_card,
        "ma200_dev": ma200_dev_card,
        "etf_vol_ratio": etf_vol_ratio_card,
        "tsmc_adr_premium": tsmc_adr_premium,
        "sox": sox,
        "ndx": ndx,
        "nvda": nvda,
        "dxy": dxy,
        "tnx": tnx,
        "taiex_kd": taiex_kd,
        "taiex_ma5y_10y": taiex_ma5y_10y,
        "taiex_shrink_drop": taiex_shrink_drop,
        "tw_futures_oi": tw_futures_oi,
        "tw_inst_spot": tw_inst_spot,
        "tw_valuation": tw_valuation,
        "margin": margin,
        "cnn_fg": cnn_fg,
    }

    # 4. 中長線總經參考（依 5 大觀察維度 + 估值/調查分類，走 FRED / yfinance / 官方 API）
    macro = {
        # ① 總體產出（同時 / 領先）
        "real_gdp": fetch_fred_latest("A191RL1Q225SBEA", "美國實質 GDP 季增年率", "%", 1.0, regime_real_gdp),
        "us_indpro": fetch_fred_yoy("INDPRO", "美國工業生產指數年增", regime_growth_yoy),
        "us_mfg_hightech": fetch_fred_yoy("IPG334S", "美國高科技製造生產年增", regime_growth_yoy),
        "copper_gold": copper_gold,
        "ndc_light": fetch_ndc_business_light(),
        # ② 就業與內需（同時 / 落後 / 週領先）
        "us_icsa": fetch_fred_latest("ICSA", "首次請領失業救濟金", "千人", 1e-3, regime_icsa),
        "us_unrate": fetch_fred_latest("UNRATE", "美國失業率", "%", 1.0, regime_unrate),
        "us_sahm": fetch_fred_latest("SAHMREALTIME", "薩姆規則衰退指標", "", 1.0, regime_sahm),
        "us_payems": fetch_fred_mom_diff("PAYEMS", "美國非農就業月增減", "千人", regime_payems),
        "us_retail": fetch_fred_yoy("RSAFS", "美國零售銷售年增", regime_growth_yoy),
        "us_umcsent": fetch_fred_latest("UMCSENT", "密西根消費者信心", "", 1.0, regime_umcsent),
        # ③ 物價與利率（領先：利差、PPI、原油 / 同時：CPI、PCE）
        "us_cpi": fetch_fred_yoy("CPIAUCSL", "美國 CPI 年增率", regime_cpi_pce),
        "us_core_cpi": fetch_fred_yoy("CPILFESL", "美國核心 CPI 年增率", regime_cpi_pce),
        "us_core_pce": fetch_fred_yoy("PCEPILFE", "美國核心 PCE 年增率", regime_cpi_pce),
        "us_ppi": fetch_fred_yoy("PPIACO", "美國 PPI 生產者物價年增", regime_ppi_yoy),
        "wti": wti,
        "fed_rate": fetch_fred_latest("FEDFUNDS", "Fed 聯邦基準利率", "%", 1.0, regime_fedfunds),
        "t10y2y": fetch_fred_latest("T10Y2Y", "美債 10Y-2Y 利差", "%", 1.0, regime_yield_spread),
        "t10y3m": fetch_fred_latest("T10Y3M", "美債 10Y-3M 利差", "%", 1.0, regime_yield_spread),
        # ④ 貿易與投資（領先：訂單 / 同時：出口）
        "tw_exports": fetch_fred_yoy("VALEXPTWM052N", "台灣商品出口年增（IMF/FRED）", regime_growth_yoy),
        "us_capex_orders": fetch_fred_yoy("NEWORDER", "美國資本財新訂單年增", regime_growth_yoy),
        # ⑤ 金融與信用（領先 / 同步）
        "hy_oas": fetch_fred_latest("BAMLH0A0HYM2", "美國高收益債信用利差", "%", 1.0, regime_hy_oas),
        "ig_oas": fetch_fred_latest("BAMLC0A0CM", "美國投資級債信用利差", "%", 1.0, regime_ig_oas),
        "anfci": fetch_fred_latest("ANFCI", "芝加哥金融條件指數", "", 1.0, regime_fci),
        "stlfsi4": fetch_fred_latest("STLFSI4", "聖路易金融壓力指數", "", 1.0, regime_fci),
        "us_m2": fetch_fred_yoy("M2SL", "美國 M2 貨幣供給年增", regime_m2_yoy),
        "fed_walcl": fetch_fred_latest("WALCL", "Fed 資產負債表（縮表）", "兆$", 1e-6),
        # ⑥ 估值與市場調查
        "tw_valuation": tw_valuation,
        "buffett": fetch_buffett_indicator(),
        "aaii": fetch_aaii_sentiment(),
        "nsf_watch": fetch_nsf_watch(),
    }

    # 5. 牛 / 熊總指針計算（已去除重複共線與新聞雜訊，每個獨立維度僅投 1 票）
    VOTE_INCLUDED_KEYS = {
        # 台股短線與籌碼/情緒
        "taiex",           # 整體台股趨勢（含成交金額與指崩量縮）
        "usdtwd",          # 台幣匯率
        "dxy",             # 美元指數（全球資金總開關）
        "cnn_fg",          # 全球市場情緒（內含 VIX）
        "tw_futures_oi",   # 台股期貨籌碼
        "tw_inst_spot",    # 台股現貨籌碼
        "margin",          # 散戶槓桿風險
        "etf_ma60_dev",    # 00631L 短線乖離
        "ma200_dev",       # 00631L 年線乖離（牛熊分界線）
        "etf_vol_ratio",   # 00631L 量能異常
        # 中長線位階 / 估值 / 調查
        "taiex_ma5y_10y",  # 5/10 年線長線位階
        "tw_valuation",    # 台股/台積電本益比估值
        "buffett",         # 美股長線估值基準
        "aaii",            # 散戶多空調查
        # 五大總經維度代表
        "real_gdp",        # ① 總體產出（實質 GDP）
        "copper_gold",     # ① 總體產出（銅金比領先）
        "ndc_light",       # ① 總體產出（景氣燈號，抓到時列入）
        "us_icsa",         # ② 就業與內需（週頻初領失業金）
        "us_sahm",         # ② 就業與內需（薩姆規則）
        "us_retail",       # ② 就業與內需（零售銷售年增）
        "us_core_pce",     # ③ 物價與利率（Fed 首選通膨，含 CPI）
        "wti",             # ③ 物價與利率（WTI 原油通膨前瞻）
        "t10y2y",          # ③ 物價與利率（美債殖利率利差）
        "tnx",             # ③ 物價與利率（長端利率水位）
        "tw_exports",      # ④ 貿易與投資（台灣商品出口年增）
        "us_capex_orders", # ④ 貿易與投資（美國企業資本財新訂單）
        "hy_oas",          # ⑤ 金融與信用（高收益債信用利差）
        "anfci",           # ⑤ 金融與信用（芝加哥金融條件指數）
        "us_m2",           # ⑤ 金融與信用（M2 貨幣供給流動性）
    }
    EXCLUDED_REASONS = {
        "tsmc": "與加權高度連動",
        "sox": "與加權/台積電高度連動",
        "ndx": "與費半/台積電高度連動",
        "nvda": "與費半/台積電高度連動",
        "tsmc_adr_premium": "與台積電高度連動",
        "vix": "已內含於 CNN 恐慌貪婪",
        "taiex_kd": "與季線乖離位階重疊",
        "taiex_shrink_drop": "已整併入加權指數卡",
        "us_indpro": "與實質 GDP 同屬總體產出",
        "us_mfg_hightech": "與實質 GDP/出口景氣重疊",
        "us_unrate": "已彙整進薩姆規則",
        "us_payems": "與初領失業金/薩姆規則重疊",
        "us_umcsent": "與零售銷售同屬消費",
        "us_cpi": "已整併入核心 PCE 卡",
        "us_core_cpi": "已整併入核心 PCE 卡",
        "us_ppi": "上游通膨輔助觀察",
        "fed_rate": "與 10 年美債利率重疊",
        "t10y3m": "已整併入殖利率利差卡",
        "ig_oas": "已整併入信用利差卡",
        "stlfsi4": "已整併入金融條件卡",
        "fed_walcl": "與 M2 流動性重疊",
        "nsf_watch": "事件輔助不計票",
    }

    def eval_bias(card_key: str, item: dict[str, Any] | None) -> str | None:
        if not item:
            return None
        val = item.get("close") if "close" in item else item.get("value")
        if val is None:
            return None
        rk = (item.get("regime") or {}).get("key", "")
        if rk in ("bull", "strong", "extreme_low", "low"):
            return "bull"
        if rk in ("danger", "extreme_high", "warn", "high"):
            return "bear"
        if card_key in ("taiex",):
            chg = item.get("change_pct")
            if chg is not None and chg > 0.3:
                return "bull"
            if chg is not None and chg < -0.3:
                return "bear"
        return "neutral"

    votes = []
    excluded_items = []
    name_map = {
        "taiex": "加權指數", "tsmc": "台積電", "usdtwd": "台幣匯率", "vix": "VIX",
        "etf_ma60_dev": "00631L 季線乖離", "ma200_dev": "00631L 年線乖離",
        "etf_vol_ratio": "00631L 量比", "tsmc_adr_premium": "台積電 ADR 溢價",
        "sox": "費半指數", "ndx": "那指 100", "nvda": "輝達", "dxy": "美元指數",
        "tnx": "10年美債", "taiex_kd": "大盤 KD", "taiex_ma5y_10y": "大盤 5/10 年線",
        "taiex_shrink_drop": "指崩量縮", "tw_futures_oi": "外資期貨淨空單",
        "tw_inst_spot": "三大法人現貨", "tw_valuation": "台股/台積電估值",
        "margin": "上市融資", "cnn_fg": "CNN 恐慌貪婪",
        "real_gdp": "實質 GDP", "us_indpro": "工業生產", "us_mfg_hightech": "高科技製造",
        "copper_gold": "銅金比", "ndc_light": "景氣燈號",
        "us_icsa": "初領失業金", "us_unrate": "失業率", "us_sahm": "薩姆規則",
        "us_payems": "非農就業", "us_retail": "零售銷售", "us_umcsent": "消費者信心",
        "us_cpi": "美國 CPI", "us_core_cpi": "核心 CPI", "us_core_pce": "核心 PCE",
        "us_ppi": "美國 PPI", "wti": "WTI 原油", "fed_rate": "Fed 利率",
        "t10y2y": "10Y-2Y利差", "t10y3m": "10Y-3M利差", "tw_exports": "台灣出口",
        "us_capex_orders": "資本財訂單", "hy_oas": "高收益債利差", "ig_oas": "投資級債利差",
        "anfci": "金融條件指數", "stlfsi4": "金融壓力指數", "us_m2": "美國 M2",
        "fed_walcl": "Fed 縮表/擴表", "buffett": "巴菲特指數", "aaii": "AAII 散戶",
        "nsf_watch": "國安基金",
    }
    all_cards: dict[str, dict[str, Any] | None] = {**indicators, **macro}
    bull_cnt = bear_cnt = neutral_cnt = 0
    for k, item in all_cards.items():
        if k not in VOTE_INCLUDED_KEYS:
            if k in EXCLUDED_REASONS:
                excluded_items.append({"key": k, "label": name_map.get(k, k), "reason": EXCLUDED_REASONS[k]})
            continue
        b = eval_bias(k, item)
        if b is None:
            continue
        if b == "bull":
            bull_cnt += 1
        elif b == "bear":
            bear_cnt += 1
        else:
            neutral_cnt += 1
        votes.append({"key": k, "label": name_map.get(k, k), "bias": b})

    decided = bull_cnt + bear_cnt
    total_valid = decided + neutral_cnt
    bull_pct = round(bull_cnt / decided * 100.0, 1) if decided > 0 else 50.0
    if bull_cnt > bear_cnt:
        verdict = "有利多方" if (bull_cnt - bear_cnt) <= 2 else "明顯有利多方"
        verdict_color = "#ef4444"  # 台股慣例：紅=有利多方
    elif bear_cnt > bull_cnt:
        verdict = "風險偏高（警戒）" if (bear_cnt - bull_cnt) <= 2 else "高度警戒"
        verdict_color = "#10b981"  # 台股慣例：綠=風險警戒
    else:
        verdict = "中性觀望"
        verdict_color = "#60a5fa"

    bull_bear_summary = {
        "bull_count": bull_cnt,
        "bear_count": bear_cnt,
        "neutral_count": neutral_cnt,
        "total_count": total_valid,
        "bull_pct": bull_pct,
        "verdict": verdict,
        "verdict_color": verdict_color,
        "items": votes,
        "excluded": excluded_items,
    }

    now_tw = datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M:%S (TST)")

    latest_payload = {
        "updated_at": now_tw,
        "data_date": latest_date,
        "symbol": "00631L",
        "name": "元大台灣50正2",
        "is_seeded_sample": False,
        "quote": {
            "close": round(latest_close, 2),
            "prev_close": round(prev_close, 2),
            "prev_date": prev_date,
            "change": round(daily_chg, 2),
            "change_pct": round(daily_chg_pct, 2),
            "open": round(float(latest_row["Open"]), 2) if "Open" in latest_row and not pd.isna(latest_row["Open"]) else None,
            "high": round(float(latest_row["High"]), 2) if "High" in latest_row and not pd.isna(latest_row["High"]) else None,
            "low": round(float(latest_row["Low"]), 2) if "Low" in latest_row and not pd.isna(latest_row["Low"]) else None,
            "volume_lots": daily_vol_lots,
            "ma20": round(ma20_val, 2) if ma20_val else None,
            "ma20_dev_pct": calc_pct_dist(latest_close, ma20_val) if ma20_val else None,
            "ma60": round(ma60_val, 2) if ma60_val else None,
            "ma60_dev_pct": ma60_dev,
        },
        # 舊版相容欄位（預設指向 ai_era）
        "regression": reg_ai,
        "recent_days": reg_ai["recent_days"],
        # 新版雙模式回歸
        "regressions": {
            "ai_era": reg_ai,
            "rolling_10y": reg_10y,
        },
        "indicators": indicators,
        "macro": macro,
        "bull_bear": bull_bear_summary,
    }

    (DATA_DIR / "latest.json").write_text(
        json.dumps(latest_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "history.json").write_text(
        json.dumps(hist_ai, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (DATA_DIR / "history_10y.json").write_text(
        json.dumps(hist_10y, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    print(
        f"[OK] {latest_date} 收盤 {latest_close:.2f} 元｜"
        f"AI 週期趨勢 {reg_ai['bands']['trend']:.2f} 元 (R²={reg_ai['r_squared']:.4f})｜"
        f"10年滾動趨勢 {reg_10y['bands']['trend']:.2f} 元 (R²={reg_10y['r_squared']:.4f})"
    )


if __name__ == "__main__":
    main()
