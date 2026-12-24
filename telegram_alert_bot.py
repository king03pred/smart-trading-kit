"""
관심종목 일봉 누적 갱신(data/ CSV) + 상태 저장(state.json) + 변경/신호 감지 텔레그램 봇

동작 방식:
1. data/{code}.csv 에 종목별 일봉 데이터를 누적 저장하고, 실행 시 최근 구간만 추가 다운로드해 병합합니다.
2. state.json 에 종목별 최적 변수와 마지막 알림 시그널을 저장합니다.
3. 기본 7일 주기(또는 최초 실행 / --force-reoptimize)로 워크포워드 최적화를 수행해,
   이전 변수와 달라졌을 때만 '최적변수 변경' 알림을 생성합니다.
4. 오늘 종가 기준 신규 매수(B1~B3) 또는 매도(S1~S3) 시그널이 발생했을 때만
   '~종목 매수신호 발생' / '~종목 매도신호 발생' 알림을 텔레그램으로 전송합니다.

로컬 테스트:
    python telegram_alert_bot.py --dry-run --always-notify
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
DATA_DIR = Path("data")
STATE_FILE = Path("state.json")

DEFAULT_WATCHLIST: List[Dict[str, str]] = [
    {"code": "005930", "name": "삼성전자"},
    {"code": "000660", "name": "SK하이닉스"},
    {"code": "005380", "name": "현대차"},
    {"code": "NVDA", "name": "엔비디아"},
]


@dataclass(frozen=True)
class StrategyConfig:
    ema_len: int = 20
    rsi_len: int = 14
    rsi_os: float = 30.0
    rsi_ob: float = 70.0
    vol_ma_len: int = 20
    vol_mult: float = 1.2
    breakout_vol_mult: float = 1.5
    atr_len: int = 14
    atr_mult: float = 2.5
    lookback: int = 22
    buy1_weight: float = 0.30
    buy2_weight: float = 0.50
    buy3_weight: float = 0.20
    sell1_ratio: float = 0.30
    sell2_ratio: float = 0.50
    fee_rate: float = 0.0015

    def to_param_dict(self) -> dict:
        return {
            "ema_len": self.ema_len,
            "atr_mult": self.atr_mult,
            "rsi_ob": self.rsi_ob,
            "lookback": self.lookback,
        }

    @classmethod
    def from_param_dict(cls, d: dict) -> "StrategyConfig":
        return cls(
            ema_len=int(d.get("ema_len", 20)),
            atr_mult=float(d.get("atr_mult", 2.5)),
            rsi_ob=float(d.get("rsi_ob", 70.0)),
            lookback=int(d.get("lookback", 22)),
        )


# ---------------------------------------------------------------------------
# 1. 주가 데이터 다운로드 및 data/ CSV 일봉 누적 갱신
# ---------------------------------------------------------------------------
def _safe_filename(code: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", code.strip())


def download_ohlcv_range(code: str, start_str: str, end_str: str) -> pd.DataFrame:
    """국내 6자리 코드는 FinanceDataReader, 영문 티커는 yfinance로 일봉을 가져옵니다."""
    code = code.strip()
    if re.fullmatch(r"\d{6}", code):
        import FinanceDataReader as fdr

        df = fdr.DataReader(code, start_str, end_str)
        if df is None or df.empty:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        out.index = pd.to_datetime(out.index)
        out = out.sort_index().dropna(subset=["Close"])
        for col in ("Open", "High", "Low"):
            out.loc[out[col] <= 0, col] = out.loc[out[col] <= 0, "Close"]
        out["Volume"] = out["Volume"].fillna(0.0)
        return out

    import yfinance as yf

    df = yf.download(code, start=start_str, end=end_str, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def load_and_update_ohlcv(code: str, data_dir: Path = DATA_DIR, years: int = 4) -> pd.DataFrame:
    """
    data/{code}.csv 를 읽어 마지막 날짜 이후 신규 일봉만 추가 다운로드·병합한 뒤 저장합니다.
    파일이 없으면 최근 years년 전체를 내려받아 생성합니다.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"{_safe_filename(code)}.csv"
    today = datetime.now(KST).date()
    end_str = (today + timedelta(days=1)).strftime("%Y-%m-%d")

    existing: Optional[pd.DataFrame] = None
    if csv_path.exists():
        existing = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        existing = existing[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).sort_index()

    if existing is not None and not existing.empty:
        last_dt = existing.index[-1].date()
        # 최근 5일 겹쳐서 조회해 수정주가·늦은 확정치 반영
        fetch_start = (last_dt - timedelta(days=5)).strftime("%Y-%m-%d")
        fresh = download_ohlcv_range(code, fetch_start, end_str)
        if not fresh.empty:
            merged = pd.concat([existing, fresh])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            merged = existing
    else:
        start_str = (today - timedelta(days=int(years * 365.25))).strftime("%Y-%m-%d")
        merged = download_ohlcv_range(code, start_str, end_str)
        if merged.empty:
            raise ValueError(f"초기 주가 데이터 조회 실패: {code}")

    # 최근 5년치만 유지해 저장소 용량 절약
    cutoff = pd.Timestamp(today) - pd.DateOffset(years=5)
    merged = merged.loc[merged.index >= cutoff]
    merged.index.name = "Date"
    merged.to_csv(csv_path, encoding="utf-8-sig")
    return merged


# ---------------------------------------------------------------------------
# 2. 지표 계산 & 백테스트
# ---------------------------------------------------------------------------
def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    open_ = data["Open"]
    volume = data["Volume"]

    data["EMA"] = close.ewm(span=cfg.ema_len, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / cfg.rsi_len, min_periods=cfg.rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / cfg.rsi_len, min_periods=cfg.rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    data["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    data["Vol_MA"] = volume.rolling(cfg.vol_ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    data["ATR"] = tr.ewm(alpha=1.0 / cfg.atr_len, min_periods=cfg.atr_len, adjust=False).mean()

    prev_high_max = high.shift(1).rolling(cfg.lookback).max()
    raw_stop = high.rolling(cfg.lookback).max() - data["ATR"] * cfg.atr_mult
    trail_stop = np.full(len(data), np.nan, dtype=float)
    close_vals = close.to_numpy(dtype=float)
    raw_vals = raw_stop.to_numpy(dtype=float)

    for i in range(len(data)):
        if np.isnan(raw_vals[i]):
            continue
        if i == 0 or np.isnan(trail_stop[i - 1]):
            trail_stop[i] = raw_vals[i]
        elif close_vals[i] > trail_stop[i - 1]:
            trail_stop[i] = max(raw_vals[i], trail_stop[i - 1])
        else:
            trail_stop[i] = raw_vals[i]

    data["Trail_Stop"] = trail_stop
    prev_trail = data["Trail_Stop"].shift(1)

    data["Buy1"] = (
        (data["RSI"] > cfg.rsi_os)
        & (data["RSI"].shift(1) <= cfg.rsi_os)
        & (close > open_)
        & (volume > data["Vol_MA"] * cfg.vol_mult)
    )
    data["Buy2"] = (
        (close > data["EMA"])
        & (close.shift(1) <= data["EMA"].shift(1))
        & (data["MACD"] > data["MACD_Signal"])
    )
    data["Buy3"] = (
        (close > data["EMA"])
        & (close > prev_high_max)
        & (close.shift(1) <= prev_high_max.shift(1))
        & (volume > data["Vol_MA"] * cfg.breakout_vol_mult)
    )

    data["Sell1"] = (
        (data["RSI"] < cfg.rsi_ob)
        & (data["RSI"].shift(1) >= cfg.rsi_ob)
        & (close < open_)
        & (volume > data["Vol_MA"] * cfg.vol_mult)
    )
    data["Sell2"] = (
        (close < data["EMA"])
        & (close.shift(1) >= data["EMA"].shift(1))
        & (data["MACD"] < data["MACD_Signal"])
    )
    data["Sell3"] = (close < prev_trail) & (close.shift(1) >= prev_trail)
    return data


def simulate_metrics(df: pd.DataFrame, cfg: StrategyConfig, eval_start: pd.Timestamp) -> dict:
    data = compute_indicators(df, cfg)
    sim = data.loc[data.index >= eval_start]
    if len(sim) < 20:
        return {"total_return": 0.0, "mdd": 0.0, "sharpe": 0.0}

    initial_capital = 10_000_000.0
    cash = initial_capital
    shares = 0.0
    cycle_budget = initial_capital
    b1_used = b2_used = b3_used = False
    s1_used = s2_used = False

    closes = sim["Close"].to_numpy(dtype=float)
    b1_sig = sim["Buy1"].to_numpy(dtype=bool)
    b2_sig = sim["Buy2"].to_numpy(dtype=bool)
    b3_sig = sim["Buy3"].to_numpy(dtype=bool)
    s1_sig = sim["Sell1"].to_numpy(dtype=bool)
    s2_sig = sim["Sell2"].to_numpy(dtype=bool)
    s3_sig = sim["Sell3"].to_numpy(dtype=bool)
    equity = np.empty(len(sim), dtype=float)

    for i in range(len(sim)):
        price = closes[i]
        if shares > 0.0:
            if s3_sig[i]:
                cash += shares * price * (1.0 - cfg.fee_rate)
                shares = 0.0
                b1_used = b2_used = b3_used = False
                s1_used = s2_used = False
                equity[i] = cash
                continue
            if s1_sig[i] and not s1_used:
                qty = shares * cfg.sell1_ratio
                cash += qty * price * (1.0 - cfg.fee_rate)
                shares -= qty
                s1_used = True
            if s2_sig[i] and not s2_used:
                qty = shares * cfg.sell2_ratio
                cash += qty * price * (1.0 - cfg.fee_rate)
                shares -= qty
                s2_used = True

        if not (s1_used or s2_used) and cash > 1.0:
            if shares == 0.0:
                cycle_budget = cash
            for flag, used, w, slot in (
                (b1_sig[i], b1_used, cfg.buy1_weight, 1),
                (b2_sig[i], b2_used, cfg.buy2_weight, 2),
                (b3_sig[i], b3_used, cfg.buy3_weight, 3),
            ):
                if flag and not used:
                    invest = min(cash, cycle_budget * w)
                    if invest > 1.0:
                        shares += (invest * (1.0 - cfg.fee_rate)) / price
                        cash -= invest
                    if slot == 1:
                        b1_used = True
                    elif slot == 2:
                        b2_used = True
                    else:
                        b3_used = True
        equity[i] = cash + shares * price

    eq = pd.Series(equity, index=sim.index)
    total_ret = float((eq.iloc[-1] / initial_capital - 1.0) * 100.0)
    mdd = float(((eq / eq.cummax()) - 1.0).min() * 100.0)
    daily_ret = eq.pct_change().dropna()
    sharpe = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252)) if daily_ret.std() > 0 else 0.0
    return {"total_return": round(total_ret, 2), "mdd": round(mdd, 2), "sharpe": round(sharpe, 2)}


def run_walk_forward_opt(df: pd.DataFrame) -> Tuple[StrategyConfig, str, float, float]:
    """최근 3년 데이터를 6개월 단위로 이동 검증해 추천 실전 변수와 안정성 등급을 반환합니다."""
    ema_list = [10, 15, 20, 30]
    atr_list = [2.0, 2.5, 3.0, 3.5]
    rsi_ob_list = [70.0, 75.0]
    lookback_list = [14, 22]
    combos = list(itertools.product(ema_list, atr_list, rsi_ob_list, lookback_list))

    end_dt = df.index[-1]
    start_dt = end_dt - pd.DateOffset(years=3)
    warmup_start = start_dt - pd.DateOffset(days=110)
    work_df = df.loc[df.index >= warmup_start]
    window_df = df.loc[df.index >= start_dt]

    fold_params: List[Tuple[int, float, float, int]] = []
    oos_returns: List[float] = []
    oos_sharpes: List[float] = []

    fold_start = window_df.index[0]
    while True:
        train_end = fold_start + pd.DateOffset(months=12)
        test_end = train_end + pd.DateOffset(months=6)
        train_slice = work_df.loc[work_df.index < train_end]
        train_eval = train_slice.loc[train_slice.index >= fold_start]
        test_eval = window_df.loc[(window_df.index >= train_end) & (window_df.index < test_end)]
        if len(train_eval) < 60 or len(test_eval) < 25:
            break

        best_cfg = StrategyConfig()
        best_score = -1e18
        for ema_len, atr_mult, rsi_ob, lb in combos:
            cfg = StrategyConfig(ema_len=ema_len, atr_mult=atr_mult, rsi_ob=rsi_ob, lookback=lb)
            m_tr = simulate_metrics(train_slice, cfg, eval_start=fold_start)
            if m_tr["sharpe"] > best_score:
                best_score = m_tr["sharpe"]
                best_cfg = cfg

        oos_input = work_df.loc[work_df.index < test_end]
        m_oos = simulate_metrics(oos_input, best_cfg, eval_start=test_eval.index[0])
        fold_params.append((best_cfg.ema_len, best_cfg.atr_mult, best_cfg.rsi_ob, best_cfg.lookback))
        oos_returns.append(m_oos["total_return"])
        oos_sharpes.append(m_oos["sharpe"])
        fold_start = fold_start + pd.DateOffset(months=6)

    if not fold_params:
        return StrategyConfig(), "데이터부족", 0.0, 0.0

    arr = np.array(fold_params, dtype=float)
    rec_cfg = StrategyConfig(
        ema_len=int(round(float(np.median(arr[:, 0])))),
        atr_mult=round(float(np.median(arr[:, 1])), 1),
        rsi_ob=round(float(np.median(arr[:, 2])), 1),
        lookback=int(round(float(np.median(arr[:, 3])))),
    )
    pos_ratio = round(float(np.mean([r > 0 for r in oos_returns]) * 100.0), 1)
    avg_sharpe = round(float(np.mean(oos_sharpes)), 2)
    if pos_ratio >= 60.0 and avg_sharpe >= 0.5:
        grade = "안정"
    elif pos_ratio >= 40.0:
        grade = "보통"
    else:
        grade = "주의"
    return rec_cfg, grade, pos_ratio, avg_sharpe


# ---------------------------------------------------------------------------
# 3. 상태(state.json) 비교, 변경 감지 & 시그널 평가
# ---------------------------------------------------------------------------
def load_state(state_path: Path = STATE_FILE) -> dict:
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state: dict, state_path: Path = STATE_FILE) -> None:
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _needs_reoptimize(prev_entry: Optional[dict], today_str: str, reoptimize_days: int, force: bool) -> bool:
    if force or not prev_entry or "params" not in prev_entry or not prev_entry.get("last_wf_date"):
        return True
    last_dt = datetime.strptime(prev_entry["last_wf_date"], "%Y-%m-%d").date()
    today_dt = datetime.strptime(today_str, "%Y-%m-%d").date()
    return (today_dt - last_dt).days >= reoptimize_days


def evaluate_ticker_with_state(
    code: str,
    name: str,
    df: pd.DataFrame,
    prev_entry: Optional[dict],
    reoptimize_days: int = 7,
    force_reoptimize: bool = False,
) -> Tuple[dict, dict]:
    """
    이전 state와 비교해:
    - 필요 시 워크포워드 재최적화 및 변수 변경 감지
    - 최신 종가 기준 신규 매수·매도 시그널 감지 (중복 알림 차단)
    """
    today_str = datetime.now(KST).strftime("%Y-%m-%d")
    old_params = prev_entry.get("params") if prev_entry else None
    param_changed = False
    is_initial = prev_entry is None

    if _needs_reoptimize(prev_entry, today_str, reoptimize_days, force_reoptimize):
        cfg, grade, pos_ratio, avg_sharpe = run_walk_forward_opt(df)
        new_params = cfg.to_param_dict()
        if old_params is not None and new_params != old_params:
            param_changed = True
        last_wf_date = today_str
    else:
        assert prev_entry is not None
        cfg = StrategyConfig.from_param_dict(prev_entry["params"])
        new_params = cfg.to_param_dict()
        grade = prev_entry.get("wf_grade", "보통")
        pos_ratio = float(prev_entry.get("wf_pos_ratio", 0.0))
        avg_sharpe = float(prev_entry.get("wf_avg_sharpe", 0.0))
        last_wf_date = prev_entry.get("last_wf_date", today_str)

    latest_df = compute_indicators(df, cfg)
    last = latest_df.iloc[-1]
    prev_bar = latest_df.iloc[-2] if len(latest_df) >= 2 else last
    as_of = latest_df.index[-1].strftime("%Y-%m-%d")

    buy_signals: List[str] = []
    sell_signals: List[str] = []
    if bool(last["Buy1"]):
        buy_signals.append("B1 과매도 반등(30%)")
    if bool(last["Buy2"]):
        buy_signals.append("B2 추세전환 본매수(50%)")
    if bool(last["Buy3"]):
        buy_signals.append("B3 돌파확인 추가매수(20%)")
    if bool(last["Sell1"]):
        sell_signals.append("S1 과열 분할매도(30%)")
    if bool(last["Sell2"]):
        sell_signals.append("S2 추세이탈 본매도(50%)")
    if bool(last["Sell3"]):
        sell_signals.append("S3 ATR 스톱 최종청산(전량)")

    all_signals = buy_signals + sell_signals
    prev_sig_date = prev_entry.get("last_signal_date") if prev_entry else None
    prev_sigs = prev_entry.get("last_signals", []) if prev_entry else []
    is_new_signal = bool(all_signals) and not (prev_sig_date == as_of and prev_sigs == all_signals)

    close_px = float(last["Close"])
    chg_pct = ((close_px / float(prev_bar["Close"])) - 1.0) * 100.0 if float(prev_bar["Close"]) > 0 else 0.0
    stop_px = float(last["Trail_Stop"]) if pd.notna(last["Trail_Stop"]) else close_px
    stop_gap_pct = ((stop_px / close_px) - 1.0) * 100.0 if close_px > 0 else 0.0

    new_entry = {
        "name": name,
        "params": new_params,
        "wf_grade": grade,
        "wf_pos_ratio": pos_ratio,
        "wf_avg_sharpe": avg_sharpe,
        "last_wf_date": last_wf_date,
        "last_data_date": as_of,
        "last_close": round(close_px, 2),
        "last_stop_px": round(stop_px, 2),
        "last_signal_date": as_of if all_signals else prev_sig_date,
        "last_signals": all_signals if all_signals else prev_sigs,
    }

    event = {
        "code": code,
        "name": name,
        "as_of": as_of,
        "close": close_px,
        "chg_pct": round(chg_pct, 2),
        "ema": float(last["EMA"]),
        "rsi": round(float(last["RSI"]), 1),
        "stop_px": stop_px,
        "stop_gap_pct": round(stop_gap_pct, 2),
        "old_params": old_params,
        "new_params": new_params,
        "param_changed": param_changed,
        "is_initial": is_initial,
        "grade": grade,
        "buy_signals": buy_signals,
        "sell_signals": sell_signals,
        "is_new_signal": is_new_signal,
    }
    return new_entry, event


# ---------------------------------------------------------------------------
# 4. 텔레그램 메시지 작성 (신호 발생 / 변수 변경 시에만 발송)
# ---------------------------------------------------------------------------
def format_price(code: str, value: float) -> str:
    return f"{value:,.0f}원" if re.fullmatch(r"\d{6}", code) else f"${value:,.2f}"


def _diff_params_text(old_p: dict, new_p: dict) -> str:
    labels = [("ema_len", "EMA"), ("atr_mult", "ATR×"), ("rsi_ob", "RSI"), ("lookback", "고가기간")]
    diffs = [f"{lbl} {old_p.get(k)}→{new_p.get(k)}" for k, lbl in labels if old_p.get(k) != new_p.get(k)]
    return ", ".join(diffs)


def build_notification_message(events: List[dict], errors: List[str], always_notify: bool = False) -> Optional[str]:
    """신규 매수·매도 신호나 최적 변수 변경이 있을 때만 메시지를 생성합니다."""
    sig_events = [e for e in events if e["is_new_signal"]]
    chg_events = [e for e in events if e["param_changed"]]
    init_events = [e for e in events if e["is_initial"]]

    if not (sig_events or chg_events or init_events or always_notify):
        return None

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    lines = [f"🔔 [스마트 매매 알림] {now_str}\n"]

    if sig_events:
        lines.append("🚨 매수·매도 시그널 발생")
        for e in sig_events:
            code, name = e["code"], e["name"]
            if e["buy_signals"]:
                lines.append(
                    f"🟢 {name}({code}) 매수신호 발생!\n"
                    f"   신호: {', '.join(e['buy_signals'])}\n"
                    f"   현재가: {format_price(code, e['close'])} ({e['chg_pct']:+.2f}%) | ATR 스톱: {format_price(code, e['stop_px'])} ({e['stop_gap_pct']:+.2f}%)"
                )
            if e["sell_signals"]:
                lines.append(
                    f"🔴 {name}({code}) 매도신호 발생!\n"
                    f"   신호: {', '.join(e['sell_signals'])}\n"
                    f"   현재가: {format_price(code, e['close'])} ({e['chg_pct']:+.2f}%) | ATR 스톱: {format_price(code, e['stop_px'])} ({e['stop_gap_pct']:+.2f}%)"
                )
        lines.append("")

    if chg_events:
        lines.append("🔄 종목별 최적 변수 갱신")
        for e in chg_events:
            diff_str = _diff_params_text(e["old_params"], e["new_params"])
            lines.append(
                f"• {e['name']}({e['code']}): {diff_str}\n"
                f"  ATR 스톱: {format_price(e['code'], e['stop_px'])} ({e['stop_gap_pct']:+.2f}%) | 안정성: {e['grade']}"
            )
        lines.append("")

    if init_events and not sig_events and not chg_events:
        lines.append("🆕 신규 등록 종목 초기 최적화 완료")
        for e in init_events:
            p = e["new_params"]
            lines.append(
                f"• {e['name']}({e['code']}): EMA {p['ema_len']} / ATR×{p['atr_mult']} / RSI {int(p['rsi_ob'])} / 고가 {p['lookback']}일\n"
                f"  현재가 {format_price(e['code'], e['close'])} | ATR 스톱 {format_price(e['code'], e['stop_px'])} ({e['stop_gap_pct']:+.2f}%) | {e['grade']}"
            )
        lines.append("")

    if always_notify and not (sig_events or chg_events or init_events):
        lines.append("✅ 오늘 신규 매수·매도 시그널 및 변수 변동 없음")
        for e in events:
            p = e["new_params"]
            lines.append(
                f"• {e['name']}({e['code']}): {format_price(e['code'], e['close'])} ({e['chg_pct']:+.2f}%) | "
                f"스톱 {format_price(e['code'], e['stop_px'])} | EMA {p['ema_len']}/ATR×{p['atr_mult']}"
            )
        lines.append("")

    if errors:
        lines.append("⚠️ 조회 오류 종목")
        lines.extend(errors)

    return "\n".join(lines).strip()


def send_telegram_message(token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    max_len = 3900
    for i in range(0, len(text), max_len):
        payload = json.dumps({"chat_id": chat_id, "text": text[i : i + max_len]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status != 200:
                raise RuntimeError(f"텔레그램 전송 실패 (HTTP {resp.status})")


def load_watchlist() -> List[Dict[str, str]]:
    raw = os.environ.get("WATCHLIST_JSON", "").strip()
    if raw:
        return json.loads(raw)
    if os.path.exists("watchlist.json"):
        with open("watchlist.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_WATCHLIST


def main() -> None:
    parser = argparse.ArgumentParser(description="주가 누적 갱신 + 상태 비교 텔레그램 알림 봇")
    parser.add_argument("--dry-run", action="store_true", help="텔레그램 발송 없이 콘솔 출력만 수행")
    parser.add_argument("--reoptimize-days", type=int, default=7, help="워크포워드 재탐색 주기(일, 기본 7일)")
    parser.add_argument("--force-reoptimize", action="store_true", help="주기와 무관하게 즉시 전체 재최적화")
    parser.add_argument("--always-notify", action="store_true", help="변동이 없어도 현재 상태 요약 발송")
    args = parser.parse_args()

    force_reopt = args.force_reoptimize or os.environ.get("FORCE_REOPTIMIZE", "").lower() == "true"
    always_notify = args.always_notify or os.environ.get("ALWAYS_NOTIFY", "").lower() == "true"

    watchlist = load_watchlist()
    state = load_state()
    events: List[dict] = []
    errors: List[str] = []

    for item in watchlist:
        code, name = item["code"].strip(), item["name"].strip()
        try:
            df = load_and_update_ohlcv(code)
            new_entry, event = evaluate_ticker_with_state(
                code=code,
                name=name,
                df=df,
                prev_entry=state.get(code),
                reoptimize_days=args.reoptimize_days,
                force_reoptimize=force_reopt,
            )
            state[code] = new_entry
            events.append(event)
        except Exception as exc:
            errors.append(f"• {name}({code}): {exc}")

    save_state(state)

    msg = build_notification_message(events, errors, always_notify=always_notify)
    if msg is None:
        print("변동 사항 및 신규 매수·매도 시그널 없음 — 텔레그램 발송을 생략합니다.")
        return

    print(msg)
    if not args.dry_run:
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if not token or not chat_id:
            raise EnvironmentError("TELEGRAM_BOT_TOKEN 및 TELEGRAM_CHAT_ID 환경변수가 필요합니다.")
        send_telegram_message(token, chat_id, msg)
        print("\n텔레그램 알림 전송 완료.")


if __name__ == "__main__":
    main()
