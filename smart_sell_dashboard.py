"""
3단계 스마트 매수·매도 지표(Smart Buy & Sell System) 파라미터 최적화 & 워크포워드 검증 대시보드
- 국내 주식: FinanceDataReader (종목명 또는 6자리 코드 검색)
- HTS 파일: 엑셀(.xlsx/.xls) / CSV(UTF-8/CP949) 자동 파싱
- 해외 주식: yfinance 직접 다운로드
- 매매 로직: 3단계 분할 매수(B1·B2·B3) + 3단계 분할 매도(S1·S2·S3)
- 검증 기능: Grid Search 히트맵 + 6개월 이동 워크포워드(Walk-Forward) 안정성 체크

필요 패키지 설치:
    pip install streamlit finance-datareader yfinance pandas numpy openpyxl plotly

실행 방법:
    streamlit run smart_sell_dashboard.py
"""

from __future__ import annotations

import io
import itertools
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# ---------------------------------------------------------------------------
# 1. 전략 설정 및 데이터 모델
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StrategyConfig:
    ema_len: int = 20
    rsi_len: int = 14
    rsi_os: float = 30.0       # 1차 과매도 반등 매수 기준
    rsi_ob: float = 70.0       # 1차 과열 분할 매도 기준
    vol_ma_len: int = 20
    vol_mult: float = 1.2
    breakout_vol_mult: float = 1.5
    atr_len: int = 14
    atr_mult: float = 2.5
    lookback: int = 22
    buy_mode: str = "staged"   # "staged" (3단계 분할매수) | "single" (B2 전액매수)
    buy1_weight: float = 0.30  # B1 과매도 반등 (가용현금 대비 목표 비중)
    buy2_weight: float = 0.50  # B2 추세 전환 본매수
    buy3_weight: float = 0.20  # B3 신고가 돌파 피라미딩
    sell1_ratio: float = 0.30  # S1 과열 분할매도 (보유수량 대비)
    sell2_ratio: float = 0.50  # S2 추세이탈 본매도 (잔여수량 대비)
    fee_rate: float = 0.0015


# ---------------------------------------------------------------------------
# 2. 데이터 로더 (FinanceDataReader 국내종목 + HTS 엑셀/CSV + yfinance 해외종목)
# ---------------------------------------------------------------------------
COLUMN_ALIASES: Dict[str, List[str]] = {
    "Date": ["date", "날짜", "일자", "거래일", "거래일자", "datetime", "time", "기준일"],
    "Open": ["open", "시가", "시초가"],
    "High": ["high", "고가", "최고가"],
    "Low": ["low", "저가", "최저가"],
    "Close": ["close", "종가", "현재가", "수정종가", "adj close"],
    "Volume": ["volume", "거래량", "누적거래량", "체결량"],
}


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """쉼표, 공백, 통화기호 등이 섞인 HTS 숫자 문자열을 float으로 변환합니다."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("원", "", regex=False)
        .str.replace(" ", "", regex=False)
        .replace({"": np.nan, "-": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def read_uploaded_raw(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """업로드된 엑셀(.xlsx/.xls) 또는 CSV(UTF-8/CP949/EUC-KR)를 원본 DataFrame으로 읽습니다."""
    lower = filename.lower()
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))

    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 인코딩을 판별하지 못했습니다. UTF-8 또는 EUC-KR 형식으로 다시 저장해 주세요.")


def detect_column_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    """HTS 한글/영문 컬럼명을 표준 OHLCV 컬럼으로 자동 매핑합니다."""
    norm_map = {str(c).strip().lower(): c for c in columns}
    detected: Dict[str, Optional[str]] = {}
    for std_col, aliases in COLUMN_ALIASES.items():
        match = None
        for alias in aliases:
            if alias in norm_map:
                match = norm_map[alias]
                break
        if match is None:
            for norm_c, orig_c in norm_map.items():
                if any(alias in norm_c for alias in aliases):
                    match = orig_c
                    break
        detected[std_col] = match
    return detected


def normalize_ohlcv(raw_df: pd.DataFrame, col_map: Dict[str, str]) -> pd.DataFrame:
    """매핑된 컬럼을 기준으로 표준 OHLCV(날짜 오름차순 인덱스) DataFrame을 생성합니다."""
    df = pd.DataFrame()
    df["Date"] = pd.to_datetime(raw_df[col_map["Date"]], errors="coerce")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = _clean_numeric_series(raw_df[col_map[col]])

    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"]).copy()
    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    df = df.set_index("Date")
    if df.empty:
        raise ValueError("유효한 주가 데이터가 없습니다. 컬럼 매핑과 날짜/숫자 형식을 확인해 주세요.")
    return df


@st.cache_data(ttl=86400, show_spinner=False)
def load_krx_listing() -> pd.DataFrame:
    """FinanceDataReader에서 KRX(코스피·코스닥·코넥스) 상장 종목 목록을 가져옵니다."""
    import FinanceDataReader as fdr

    listing = fdr.StockListing("KRX")
    code_col = "Code" if "Code" in listing.columns else "Symbol"
    name_col = "Name"
    market_col = "Market" if "Market" in listing.columns else None

    out = pd.DataFrame(
        {
            "Code": listing[code_col].astype(str).str.strip().str.zfill(6),
            "Name": listing[name_col].astype(str).str.strip(),
            "Market": listing[market_col].astype(str).str.strip() if market_col else "KRX",
        }
    )
    return out.drop_duplicates(subset=["Code"]).reset_index(drop=True)


def search_krx_candidates(query: str, listing: Optional[pd.DataFrame]) -> pd.DataFrame:
    """종목명(부분 일치 포함) 또는 6자리 종목코드로 KRX 종목 후보를 검색합니다."""
    q = query.strip()
    if not q:
        return pd.DataFrame(columns=["Code", "Name", "Market"])

    if listing is None or listing.empty:
        if re.fullmatch(r"\d{6}", q):
            return pd.DataFrame([{"Code": q, "Name": q, "Market": "KRX"}])
        return pd.DataFrame(columns=["Code", "Name", "Market"])

    if re.fullmatch(r"\d{6}", q):
        exact_code = listing[listing["Code"] == q]
        if not exact_code.empty:
            return exact_code.reset_index(drop=True)
        return pd.DataFrame([{"Code": q, "Name": q, "Market": "KRX"}])

    q_lower = q.lower()
    exact_name = listing[listing["Name"].str.lower() == q_lower]
    if not exact_name.empty:
        return exact_name.reset_index(drop=True)

    partial = listing[
        listing["Name"].str.lower().str.contains(q_lower, regex=False)
        | listing["Code"].str.contains(q, regex=False)
    ]
    starts = partial["Name"].str.lower().str.startswith(q_lower)
    return pd.concat([partial[starts], partial[~starts]]).head(20).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def download_fdr_data(code: str, start: str, end: str) -> pd.DataFrame:
    """FinanceDataReader에서 국내 주식 일봉 OHLCV 데이터를 다운로드합니다."""
    import FinanceDataReader as fdr

    df = fdr.DataReader(code.strip(), start, end)
    if df is None or df.empty:
        raise ValueError(f"종목코드 '{code}'의 주가 데이터를 불러오지 못했습니다. 코드와 기간을 확인해 주세요.")

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"불러온 데이터에 필수 컬럼이 누락되었습니다: {missing}")

    out = df[required].copy()
    out.index = pd.to_datetime(out.index)
    out = out.sort_index().dropna(subset=["Close"])
    for col in ("Open", "High", "Low"):
        out.loc[out[col] <= 0, col] = out.loc[out[col] <= 0, "Close"]
    out["Volume"] = out["Volume"].fillna(0.0)
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def download_yfinance_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """yfinance에서 해외 주식·ETF 일봉 OHLCV 데이터를 다운로드합니다."""
    import yfinance as yf

    df = yf.download(ticker.strip(), start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"'{ticker}' 데이터를 불러오지 못했습니다. 티커(예: NVDA, AAPL, QQQ)와 기간을 확인하세요.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    return df[cols].dropna().copy()


# ---------------------------------------------------------------------------
# 3. 지표 계산 & 백테스트 엔진 (3단계 매수 + 3단계 매도)
# ---------------------------------------------------------------------------
def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """EMA, RSI(Wilder), MACD, ATR 트레일링 스톱 및 3단계 매수·매도 신호를 계산합니다."""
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
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    data["ATR"] = tr.ewm(alpha=1.0 / cfg.atr_len, min_periods=cfg.atr_len, adjust=False).mean()

    prev_high_max = high.shift(1).rolling(cfg.lookback).max()
    rolling_high = high.rolling(cfg.lookback).max()
    raw_stop = rolling_high - data["ATR"] * cfg.atr_mult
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

    # --- 3단계 매수 시그널 ---
    # B1: 과매도 반등 분할매수 (RSI 30 상향돌파 + 양봉 + 거래량 1.2배)
    data["Buy1"] = (
        (data["RSI"] > cfg.rsi_os)
        & (data["RSI"].shift(1) <= cfg.rsi_os)
        & (close > open_)
        & (volume > data["Vol_MA"] * cfg.vol_mult)
    )
    # B2: 추세 전환 본매수 (EMA 상향돌파 + MACD > Signal)
    data["Buy2"] = (
        (close > data["EMA"])
        & (close.shift(1) <= data["EMA"].shift(1))
        & (data["MACD"] > data["MACD_Signal"])
    )
    # B3: 돌파 확인 추가매수 (EMA 위에서 직전 N일 최고가 상향돌파 + 거래량 1.5배)
    data["Buy3"] = (
        (close > data["EMA"])
        & (close > prev_high_max)
        & (close.shift(1) <= prev_high_max.shift(1))
        & (volume > data["Vol_MA"] * cfg.breakout_vol_mult)
    )

    # --- 3단계 매도 시그널 ---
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


def _simulate_on_indicators(
    data: pd.DataFrame,
    cfg: StrategyConfig,
    initial_capital: float = 10_000_000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """3단계 분할 매수(또는 B2 단일매수) + 3단계 분할 매도 시뮬레이션을 실행합니다."""
    sim = data.copy()
    cash = float(initial_capital)
    shares = 0.0
    total_cost_basis = 0.0
    cycle_budget = float(initial_capital)
    cycle_cost = 0.0
    cycle_proceeds = 0.0

    b1_used = b2_used = b3_used = False
    s1_used = s2_used = False

    closes = sim["Close"].to_numpy(dtype=float)
    b1_sig = sim["Buy1"].to_numpy(dtype=bool)
    b2_sig = sim["Buy2"].to_numpy(dtype=bool)
    b3_sig = sim["Buy3"].to_numpy(dtype=bool)
    s1_sig = sim["Sell1"].to_numpy(dtype=bool)
    s2_sig = sim["Sell2"].to_numpy(dtype=bool)
    s3_sig = sim["Sell3"].to_numpy(dtype=bool)
    dates = sim.index

    equity = np.empty(len(sim), dtype=float)
    trades: List[dict] = []
    cycle_returns: List[float] = []

    def _execute_buy(dt: pd.Timestamp, price: float, amount: float, label: str) -> None:
        nonlocal cash, shares, total_cost_basis, cycle_cost
        invest = min(cash, amount)
        if invest <= 1.0:
            return
        qty = (invest * (1.0 - cfg.fee_rate)) / price
        shares += qty
        cash -= invest
        total_cost_basis += invest
        cycle_cost += invest
        trades.append({"Date": dt, "Action": label, "Price": price, "Shares": qty, "Return_Pct": 0.0})

    for i in range(len(sim)):
        price = closes[i]
        dt = dates[i]

        # 1) 보유 중 매도 시그널 평가
        if shares > 0.0:
            avg_entry = (total_cost_basis / shares) if shares > 0 else price
            if s3_sig[i]:
                proceeds = shares * price * (1.0 - cfg.fee_rate)
                cash += proceeds
                cycle_proceeds += proceeds
                trades.append(
                    {
                        "Date": dt,
                        "Action": "EXIT (S3)",
                        "Price": price,
                        "Shares": shares,
                        "Return_Pct": (price / avg_entry - 1.0) * 100.0,
                    }
                )
                if cycle_cost > 0:
                    cycle_returns.append((cycle_proceeds / cycle_cost - 1.0) * 100.0)
                shares = 0.0
                total_cost_basis = 0.0
                cycle_cost = 0.0
                cycle_proceeds = 0.0
                b1_used = b2_used = b3_used = False
                s1_used = s2_used = False
                equity[i] = cash
                continue

            if s1_sig[i] and not s1_used and shares > 0:
                qty = shares * cfg.sell1_ratio
                proceeds = qty * price * (1.0 - cfg.fee_rate)
                cash += proceeds
                cycle_proceeds += proceeds
                total_cost_basis *= (1.0 - cfg.sell1_ratio)
                shares -= qty
                s1_used = True
                trades.append(
                    {
                        "Date": dt,
                        "Action": "SELL1 (30%)",
                        "Price": price,
                        "Shares": qty,
                        "Return_Pct": (price / avg_entry - 1.0) * 100.0,
                    }
                )

            if s2_sig[i] and not s2_used and shares > 0:
                qty = shares * cfg.sell2_ratio
                proceeds = qty * price * (1.0 - cfg.fee_rate)
                cash += proceeds
                cycle_proceeds += proceeds
                total_cost_basis *= (1.0 - cfg.sell2_ratio)
                shares -= qty
                s2_used = True
                trades.append(
                    {
                        "Date": dt,
                        "Action": "SELL2 (50%)",
                        "Price": price,
                        "Shares": qty,
                        "Return_Pct": (price / avg_entry - 1.0) * 100.0,
                    }
                )

        # 2) 매수 시그널 평가 (매도 진행 전 단계에서만 분할 진입)
        if not (s1_used or s2_used) and cash > 1.0:
            if shares == 0.0:
                cycle_budget = cash
                cycle_cost = 0.0
                cycle_proceeds = 0.0

            if cfg.buy_mode == "single":
                if shares == 0.0 and b2_sig[i]:
                    _execute_buy(dt, price, cash, "BUY2 (추세전환)")
                    b2_used = True
            else:
                if b1_sig[i] and not b1_used:
                    _execute_buy(dt, price, cycle_budget * cfg.buy1_weight, "BUY1 (과매도 30%)")
                    b1_used = True
                if b2_sig[i] and not b2_used:
                    _execute_buy(dt, price, cycle_budget * cfg.buy2_weight, "BUY2 (추세전환 50%)")
                    b2_used = True
                if b3_sig[i] and not b3_used:
                    _execute_buy(dt, price, cycle_budget * cfg.buy3_weight, "BUY3 (돌파확인 20%)")
                    b3_used = True

        equity[i] = cash + shares * price

    sim["Strategy_Equity"] = equity
    sim["BuyHold_Equity"] = initial_capital * (sim["Close"] / sim["Close"].iloc[0])

    metrics = _compute_metrics(sim, cycle_returns, initial_capital)
    trades_df = pd.DataFrame(trades)
    return sim, trades_df, metrics


def run_backtest(
    df: pd.DataFrame,
    cfg: StrategyConfig,
    initial_capital: float = 10_000_000.0,
    eval_start: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """지표 계산 후 백테스트를 실행합니다(eval_start 이전은 지표 워밍업 구간)."""
    data = compute_indicators(df, cfg)
    if eval_start is not None:
        data = data.loc[data.index >= eval_start]
    return _simulate_on_indicators(data, cfg, initial_capital=initial_capital)


def _compute_metrics(data: pd.DataFrame, cycle_returns: List[float], initial_capital: float) -> dict:
    strat = data["Strategy_Equity"]
    bh = data["BuyHold_Equity"]

    days = max((data.index[-1] - data.index[0]).days, 1)
    years = max(days / 365.25, 1.0 / 365.25)

    strat_ret = (strat.iloc[-1] / initial_capital - 1.0) * 100.0
    bh_ret = (bh.iloc[-1] / initial_capital - 1.0) * 100.0

    strat_cagr = ((strat.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    bh_cagr = ((bh.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    strat_mdd = float(((strat / strat.cummax()) - 1.0).min() * 100.0)
    bh_mdd = float(((bh / bh.cummax()) - 1.0).min() * 100.0)

    daily_ret = strat.pct_change().dropna()
    sharpe = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252)) if daily_ret.std() > 0 else 0.0
    calmar = float(strat_cagr / abs(strat_mdd)) if strat_mdd < 0 else 0.0

    wins = [r for r in cycle_returns if r > 0]
    losses = [r for r in cycle_returns if r <= 0]
    win_rate = (len(wins) / len(cycle_returns) * 100.0) if cycle_returns else 0.0
    pf = (sum(wins) / abs(sum(losses))) if sum(losses) < 0 else (float("inf") if wins else 0.0)

    return {
        "total_return": round(strat_ret, 2),
        "bh_return": round(bh_ret, 2),
        "cagr": round(strat_cagr, 2),
        "bh_cagr": round(bh_cagr, 2),
        "mdd": round(strat_mdd, 2),
        "bh_mdd": round(bh_mdd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "cycles": len(cycle_returns),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(pf, 2) if np.isfinite(pf) else None,
        "final_equity": round(float(strat.iloc[-1]), 0),
    }


# ---------------------------------------------------------------------------
# 4. 파라미터 최적화 (Grid Search) & 워크포워드(Walk-Forward) 안정성 검증
# ---------------------------------------------------------------------------
def run_grid_search(
    df: pd.DataFrame,
    ema_list: List[int],
    atr_mult_list: List[float],
    rsi_ob_list: List[float],
    lookback_list: List[int],
    rsi_os: float,
    buy_mode: str,
    fee_rate: float,
    initial_capital: float,
    objective: str = "sharpe",
    train_ratio: float = 0.7,
) -> pd.DataFrame:
    """지정된 파라미터 조합을 전수 탐색하여 학습·검증 구간 성과와 함께 순위를 산출합니다."""
    split_idx = int(len(df) * train_ratio)
    use_split = split_idx >= 60 and (len(df) - split_idx) >= 40
    train_df = df.iloc[:split_idx] if use_split else df
    test_start_date = df.index[split_idx] if use_split else None

    rows: List[dict] = []
    combos = list(itertools.product(ema_list, atr_mult_list, rsi_ob_list, lookback_list))

    for ema_len, atr_mult, rsi_ob, lookback in combos:
        cfg = StrategyConfig(
            ema_len=ema_len,
            atr_mult=atr_mult,
            rsi_os=rsi_os,
            rsi_ob=rsi_ob,
            lookback=lookback,
            buy_mode=buy_mode,
            fee_rate=fee_rate,
        )
        _, _, m_full = run_backtest(df, cfg, initial_capital)
        _, _, m_train = run_backtest(train_df, cfg, initial_capital) if use_split else (None, None, m_full)
        _, _, m_test = (
            run_backtest(df, cfg, initial_capital, eval_start=test_start_date)
            if test_start_date is not None
            else (None, None, None)
        )

        rows.append(
            {
                "EMA": ema_len,
                "ATR배수": atr_mult,
                "RSI과열": rsi_ob,
                "최고가기간": lookback,
                "전체수익률(%)": m_full["total_return"],
                "전체MDD(%)": m_full["mdd"],
                "샤프비율": m_full["sharpe"],
                "칼마비율": m_full["calmar"],
                "승률(%)": m_full["win_rate"],
                "매매횟수": m_full["cycles"],
                "학습수익률(%)": m_train["total_return"],
                "검증수익률(%)": m_test["total_return"] if m_test else np.nan,
                "검증샤프": m_test["sharpe"] if m_test else np.nan,
            }
        )

    res = pd.DataFrame(rows)
    sort_col_map = {
        "sharpe": "샤프비율",
        "total_return": "전체수익률(%)",
        "calmar": "칼마비율",
    }
    sort_col = sort_col_map.get(objective, "샤프비율")
    return res.sort_values(by=[sort_col, "전체수익률(%)"], ascending=False).reset_index(drop=True)


def run_walk_forward(
    df: pd.DataFrame,
    ema_list: List[int],
    atr_mult_list: List[float],
    rsi_ob_list: List[float],
    lookback_list: List[int],
    rsi_os: float,
    buy_mode: str,
    fee_rate: float,
    initial_capital: float = 10_000_000.0,
    objective: str = "sharpe",
    train_months: int = 12,
    test_months: int = 6,
    recent_years: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """최근 N년 데이터를 test_months 단위로 전진 이동하며 과적합 안정성을 진단합니다."""
    end_dt = df.index[-1]
    start_dt = end_dt - pd.DateOffset(years=recent_years)
    warmup_start = start_dt - pd.DateOffset(days=110)
    work_df = df.loc[df.index >= warmup_start].copy()
    window_df = df.loc[df.index >= start_dt].copy()

    if len(window_df) < 180:
        raise ValueError("워크포워드 검증에는 최소 1년 이상(권장 3년)의 일봉 데이터가 필요합니다.")

    combos = list(itertools.product(ema_list, atr_mult_list, rsi_ob_list, lookback_list))
    obj_metric_key = {"sharpe": "sharpe", "calmar": "calmar", "total_return": "total_return"}.get(objective, "sharpe")

    folds: List[dict] = []
    oos_equity_segments: List[pd.DataFrame] = []
    running_strat_cap = float(initial_capital)
    running_bh_cap = float(initial_capital)

    fold_start = window_df.index[0]
    fold_num = 1

    while True:
        train_end = fold_start + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)

        train_slice = work_df.loc[work_df.index < train_end]
        train_eval = train_slice.loc[train_slice.index >= fold_start]
        test_eval = window_df.loc[(window_df.index >= train_end) & (window_df.index < test_end)]

        if len(train_eval) < 60 or len(test_eval) < 25:
            break

        best_cfg: Optional[StrategyConfig] = None
        best_score = -1e18
        best_train_metrics: Optional[dict] = None

        for ema_len, atr_mult, rsi_ob, lookback in combos:
            cfg = StrategyConfig(
                ema_len=ema_len,
                atr_mult=atr_mult,
                rsi_os=rsi_os,
                rsi_ob=rsi_ob,
                lookback=lookback,
                buy_mode=buy_mode,
                fee_rate=fee_rate,
            )
            _, _, m_tr = run_backtest(train_slice, cfg, initial_capital=initial_capital, eval_start=fold_start)
            score = float(m_tr[obj_metric_key])
            if (score > best_score) or (
                score == best_score
                and best_train_metrics is not None
                and m_tr["total_return"] > best_train_metrics["total_return"]
            ):
                best_score = score
                best_cfg = cfg
                best_train_metrics = m_tr

        assert best_cfg is not None and best_train_metrics is not None

        oos_input = work_df.loc[work_df.index < test_end]
        oos_start_ts = test_eval.index[0]
        oos_sim, _, m_oos = run_backtest(
            oos_input,
            best_cfg,
            initial_capital=running_strat_cap,
            eval_start=oos_start_ts,
        )

        bh_curve = running_bh_cap * (oos_sim["Close"] / oos_sim["Close"].iloc[0])
        seg = pd.DataFrame(
            {
                "WF_Strategy_Equity": oos_sim["Strategy_Equity"],
                "WF_BuyHold_Equity": bh_curve,
                "Fold": fold_num,
            },
            index=oos_sim.index,
        )
        oos_equity_segments.append(seg)

        running_strat_cap = float(oos_sim["Strategy_Equity"].iloc[-1])
        running_bh_cap = float(bh_curve.iloc[-1])

        folds.append(
            {
                "구간": f"Fold {fold_num}",
                "학습기간": f"{train_eval.index[0].strftime('%Y-%m-%d')} ~ {train_eval.index[-1].strftime('%Y-%m-%d')}",
                "검증기간": f"{test_eval.index[0].strftime('%Y-%m-%d')} ~ {test_eval.index[-1].strftime('%Y-%m-%d')}",
                "최적EMA": best_cfg.ema_len,
                "최적ATR배수": best_cfg.atr_mult,
                "최적RSI": best_cfg.rsi_ob,
                "최적최고가기간": best_cfg.lookback,
                "학습수익률(%)": best_train_metrics["total_return"],
                "검증수익률(%)": m_oos["total_return"],
                "단순보유(%)": m_oos["bh_return"],
                "검증MDD(%)": m_oos["mdd"],
                "검증샤프": m_oos["sharpe"],
            }
        )

        fold_start = fold_start + pd.DateOffset(months=test_months)
        fold_num += 1

    if not folds:
        raise ValueError("설정한 학습/검증 개월 수에 맞는 워크포워드 구간을 만들 수 없습니다. 데이터 기간을 늘려 주세요.")

    folds_df = pd.DataFrame(folds)
    oos_curve_df = pd.concat(oos_equity_segments)
    oos_curve_df = oos_curve_df[~oos_curve_df.index.duplicated(keep="last")]

    oos_total_ret = (running_strat_cap / initial_capital - 1.0) * 100.0
    bh_total_ret = (running_bh_cap / initial_capital - 1.0) * 100.0
    oos_mdd = float(((oos_curve_df["WF_Strategy_Equity"] / oos_curve_df["WF_Strategy_Equity"].cummax()) - 1.0).min() * 100.0)
    bh_mdd = float(((oos_curve_df["WF_BuyHold_Equity"] / oos_curve_df["WF_BuyHold_Equity"].cummax()) - 1.0).min() * 100.0)

    positive_ratio = float((folds_df["검증수익률(%)"] > 0).mean() * 100.0)
    avg_oos_sharpe = float(folds_df["검증샤프"].mean())
    ema_std = float(folds_df["최적EMA"].std(ddof=0))
    atr_std = float(folds_df["최적ATR배수"].std(ddof=0))

    if positive_ratio >= 60.0 and avg_oos_sharpe >= 0.5 and oos_total_ret > 0:
        grade = "안정 (과적합 위험 낮음)"
    elif positive_ratio >= 40.0 and oos_total_ret > -5.0:
        grade = "보통 (일부 장세 민감)"
    else:
        grade = "주의 (과적합 위험 높음)"

    rec_ema = int(round(float(folds_df["최적EMA"].median())))
    rec_atr = round(float(folds_df["최적ATR배수"].median()), 1)
    rec_rsi = round(float(folds_df["최적RSI"].median()), 1)
    rec_lb = int(round(float(folds_df["최적최고가기간"].median())))

    summary = {
        "fold_count": len(folds_df),
        "oos_total_return": round(oos_total_ret, 2),
        "bh_total_return": round(bh_total_ret, 2),
        "oos_mdd": round(oos_mdd, 2),
        "bh_mdd": round(bh_mdd, 2),
        "positive_fold_ratio": round(positive_ratio, 1),
        "avg_oos_sharpe": round(avg_oos_sharpe, 2),
        "ema_std": round(ema_std, 1),
        "atr_std": round(atr_std, 2),
        "stability_grade": grade,
        "recommended": {
            "ema_len": rec_ema,
            "atr_mult": rec_atr,
            "rsi_ob": rec_rsi,
            "lookback": rec_lb,
        },
    }
    return folds_df, oos_curve_df, summary


# ---------------------------------------------------------------------------
# 5. Plotly 인터랙티브 차트 빌더
# ---------------------------------------------------------------------------
def build_price_chart(result_df: pd.DataFrame, trades_df: pd.DataFrame, title: str, cfg: StrategyConfig) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.55, 0.2, 0.25],
        subplot_titles=(f"{title} — 주가 & 3단계 매수·매도 시그널", "RSI(14)", "누적 자산 곡선 (전략 vs 단순보유)"),
    )

    fig.add_trace(
        go.Scatter(x=result_df.index, y=result_df["Close"], name="종가", line=dict(color="#2575fc", width=1.8)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=result_df.index, y=result_df["EMA"], name="추세 EMA", line=dict(color="#16a34a", width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=result_df.index,
            y=result_df["Trail_Stop"],
            name="ATR 트레일링 스톱",
            line=dict(color="#d97706", width=1.4, dash="dash"),
        ),
        row=1,
        col=1,
    )

    if not trades_df.empty:
        styles = {
            "BUY1 (과매도 30%)": ("triangle-up", "#22c55e", "B1 과매도 반등매수", 11),
            "BUY2 (추세전환 50%)": ("triangle-up", "#15803d", "B2 추세전환 본매수", 12),
            "BUY2 (추세전환)": ("triangle-up", "#15803d", "B2 추세전환 매수", 12),
            "BUY3 (돌파확인 20%)": ("star", "#0f766e", "B3 돌파확인 추가매수", 12),
            "SELL1 (30%)": ("triangle-down", "#eab308", "S1 과열 분할매도", 11),
            "SELL2 (50%)": ("triangle-down", "#f97316", "S2 추세이탈 매도", 11),
            "EXIT (S3)": ("x", "#dc2626", "S3 최종 청산", 11),
        }
        for action, (symbol, color, label, size) in styles.items():
            sub = trades_df[trades_df["Action"] == action]
            if not sub.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sub["Date"],
                        y=sub["Price"],
                        mode="markers",
                        name=label,
                        marker=dict(symbol=symbol, color=color, size=size, line=dict(color="white", width=1)),
                        hovertemplate="%{x|%Y-%m-%d}<br>" + label + "<br>가격: %{y:,.2f}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

    fig.add_trace(
        go.Scatter(x=result_df.index, y=result_df["RSI"], name="RSI(14)", line=dict(color="#6366f1", width=1.4)),
        row=2,
        col=1,
    )
    fig.add_hline(y=cfg.rsi_ob, line_dash="dash", line_color="#dc2626", row=2, col=1)
    fig.add_hline(y=cfg.rsi_os, line_dash="dash", line_color="#16a34a", row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=result_df.index,
            y=result_df["Strategy_Equity"],
            name="3단계 매매 전략",
            line=dict(color="#2575fc", width=2.0),
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=result_df.index,
            y=result_df["BuyHold_Equity"],
            name="단순 보유 (Buy & Hold)",
            line=dict(color="#6b7280", width=1.5, dash="dot"),
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        height=840,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.update_yaxes(title_text="가격", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="평가 자산", row=3, col=1)
    return fig


def build_heatmap(grid_df: pd.DataFrame, metric_col: str) -> go.Figure:
    pivot = grid_df.pivot_table(index="EMA", columns="ATR배수", values=metric_col, aggfunc="max")
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(i) for i in pivot.index],
            colorscale="RdYlGn",
            text=np.round(pivot.values, 2),
            texttemplate="%{text}",
            colorbar=dict(title=metric_col),
        )
    )
    fig.update_layout(
        title=f"파라미터 안정성 히트맵 — {metric_col} (EMA 기간 × ATR 배수)",
        xaxis_title="ATR 트레일링 배수",
        yaxis_title="추세 EMA 기간 (일)",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_walk_forward_chart(folds_df: pd.DataFrame, oos_curve_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.12,
        row_heights=[0.48, 0.52],
        subplot_titles=(
            "구간(Fold)별 학습 수익률 vs 미경험 검증(OOS) 수익률 비교",
            "워크포워드 검증(OOS) 연결 누적 자산 곡선 (전략 vs 단순보유)",
        ),
    )

    fig.add_trace(
        go.Bar(x=folds_df["구간"], y=folds_df["학습수익률(%)"], name="학습 구간 수익률(%)", marker_color="#93c5fd"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=folds_df["구간"], y=folds_df["검증수익률(%)"], name="검증(OOS) 수익률(%)", marker_color="#2575fc"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=folds_df["구간"], y=folds_df["단순보유(%)"], name="동기간 단순보유(%)", marker_color="#9ca3af"),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=oos_curve_df.index,
            y=oos_curve_df["WF_Strategy_Equity"],
            name="워크포워드 전략(OOS 연결)",
            line=dict(color="#2575fc", width=2.2),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=oos_curve_df.index,
            y=oos_curve_df["WF_BuyHold_Equity"],
            name="단순 보유 (Buy & Hold)",
            line=dict(color="#6b7280", width=1.6, dash="dot"),
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=680,
        barmode="group",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.update_yaxes(title_text="수익률 (%)", row=1, col=1)
    fig.update_yaxes(title_text="누적 평가 자산", row=2, col=1)
    return fig



MOBILE_RESPONSIVE_CSS = """
<style>
/* 기본: 데스크톱 레이아웃 유지 + 가로 넘침 방지 */
[data-testid="stAppViewContainer"],
.main {
    overflow-x: hidden;
}

/* 모바일·태블릿 세로 화면 반응형 스타일 (768px 이하) */
@media (max-width: 768px) {
    /* 페이지 전체 좌우·상단 여백 축소 */
    [data-testid="stAppViewBlockContainer"],
    .main .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 2rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        max-width: 100% !important;
    }

    /* 가로 오버플로우 방지 (표·탭은 자체 스크롤 허용) */
    html,
    body,
    [data-testid="stAppViewContainer"],
    .main {
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }

    /* 제목 크기 축소 및 자연스러운 줄바꿈 */
    h1 {
        font-size: 1.35rem !important;
        line-height: 1.35 !important;
        margin-bottom: 0.5rem !important;
        word-break: keep-all;
    }
    h2 {
        font-size: 1.15rem !important;
        line-height: 1.35 !important;
        word-break: keep-all;
    }
    h3 {
        font-size: 1.05rem !important;
        line-height: 1.35 !important;
        word-break: keep-all;
    }
    h4 {
        font-size: 0.95rem !important;
        line-height: 1.35 !important;
        word-break: keep-all;
    }

    /* 다단 컬럼: 기본 1열 스택, 좁은 화면에서 겹침 방지 */
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"],
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100% !important;
        min-width: 100% !important;
        width: 100% !important;
    }

    /* KPI 메트릭 카드 포함 행: 2열 컴팩트 그리드 (홀수 마지막 카드는 전체 폭) */
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="column"],
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.5rem) !important;
        min-width: calc(50% - 0.5rem) !important;
        width: calc(50% - 0.5rem) !important;
    }
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="column"]:last-child:nth-child(odd),
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]:last-child:nth-child(odd) {
        flex: 1 1 100% !important;
        min-width: 100% !important;
        width: 100% !important;
    }

    /* KPI 메트릭 카드 내부 스타일: 잘림 방지 및 가독성 개선 */
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 0.65rem;
        padding: 0.65rem 0.75rem !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.76rem !important;
        white-space: normal !important;
        word-break: keep-all;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.18rem !important;
        line-height: 1.25 !important;
        overflow-wrap: anywhere;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.72rem !important;
    }

    /* 탭: 가로 스와이프 스크롤 허용 */
    [data-baseweb="tab-list"] {
        display: flex !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        -webkit-overflow-scrolling: touch !important;
        scrollbar-width: none;
        gap: 0.25rem !important;
        padding-bottom: 0.15rem;
    }
    [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    [data-baseweb="tab"] {
        flex-shrink: 0 !important;
        white-space: nowrap !important;
        font-size: 0.85rem !important;
        padding: 0.5rem 0.75rem !important;
    }

    /* 버튼: 터치 친화적 크기 및 전체 너비 */
    .stButton > button,
    .stDownloadButton > button {
        width: 100% !important;
        min-height: 2.75rem !important;
        font-size: 0.92rem !important;
        padding: 0.55rem 0.85rem !important;
    }

    /* 표·데이터프레임: 가로 스크롤 유지 */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        max-width: 100% !important;
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch !important;
    }

    /* Plotly 차트: 화면 폭 맞춤 및 과도한 세로 길이 시 내부 스크롤로 서브플롯 잘림 방지 */
    [data-testid="stPlotlyChart"],
    [data-testid="stPlotlyChart"] .js-plotly-plot,
    [data-testid="stPlotlyChart"] .plot-container {
        width: 100% !important;
        max-width: 100% !important;
    }
    [data-testid="stPlotlyChart"] {
        overflow-x: auto !important;
        max-height: 75vh !important;
        overflow-y: auto !important;
        -webkit-overflow-scrolling: touch !important;
    }

    /* 알림 박스(성공/안내/경고) 여백 조정 */
    [data-testid="stAlert"] {
        padding: 0.65rem 0.8rem !important;
        font-size: 0.86rem !important;
        line-height: 1.45 !important;
    }
}

/* 초소형 화면 (480px 이하): KPI도 1열 또는 콤팩트 폰트 미세 조정 */
@media (max-width: 480px) {
    [data-testid="stMetricValue"] {
        font-size: 1.05rem !important;
    }
    h1 {
        font-size: 1.2rem !important;
    }
}
</style>
"""

# ---------------------------------------------------------------------------
# 6. Streamlit 대시보드 UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="3단계 스마트 매수·매도 최적화 대시보드",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(MOBILE_RESPONSIVE_CSS, unsafe_allow_html=True)
    st.title("3단계 스마트 매수·매도 지표 — 최적화 & 워크포워드 검증 대시보드")

    defaults = {"ema_len": 20, "atr_mult": 2.5, "rsi_os": 30.0, "rsi_ob": 70.0, "lookback": 22}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ---------------- 사이드바: 데이터 소스 ----------------
    with st.sidebar:
        st.header("1. 주가 데이터 불러오기")
        source = st.radio(
            "데이터 입력 방식",
            [
                "국내 주식 검색 (FinanceDataReader)",
                "HTS 엑셀 / CSV 업로드",
                "해외 주식 다운로드 (yfinance)",
            ],
        )

        df: Optional[pd.DataFrame] = None
        asset_label = ""
        default_start = (pd.Timestamp.today() - pd.DateOffset(years=4)).date()

        if source == "국내 주식 검색 (FinanceDataReader)":
            query = st.text_input(
                "종목명 또는 6자리 코드",
                value="삼성전자",
                help="예: 삼성전자, SK하이닉스, 현대차, 005930, 000660",
            )
            c1, c2 = st.columns(2)
            start_date = c1.date_input("시작일", value=default_start)
            end_date = c2.date_input("종료일", value=pd.Timestamp.today().date())

            listing: Optional[pd.DataFrame] = None
            try:
                listing = load_krx_listing()
            except Exception:
                st.caption("KRX 전체 종목 목록을 불러오지 못해 6자리 코드 직접 입력 모드로 동작합니다.")

            candidates = search_krx_candidates(query, listing)
            if candidates.empty:
                st.warning("일치하는 국내 종목이 없습니다. 정확한 종목명이나 6자리 코드를 입력해 주세요.")
            else:
                options = [
                    f"{row['Name']} ({row['Code']} · {row['Market']})"
                    for _, row in candidates.iterrows()
                ]
                selected_idx = 0
                if len(options) > 1:
                    chosen = st.selectbox("검색된 종목 선택", options, index=0)
                    selected_idx = options.index(chosen)

                sel_row = candidates.iloc[selected_idx]
                sel_code = str(sel_row["Code"])
                sel_name = str(sel_row["Name"])

                try:
                    df = download_fdr_data(
                        sel_code,
                        start_date.strftime("%Y-%m-%d"),
                        end_date.strftime("%Y-%m-%d"),
                    )
                    asset_label = f"{sel_name} ({sel_code})"
                    st.success(
                        f"{asset_label} · {len(df):,}거래일 로드 완료 "
                        f"({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})"
                    )
                except Exception as exc:
                    st.error(str(exc))

        elif source == "HTS 엑셀 / CSV 업로드":
            uploaded = st.file_uploader("HTS에서 저장한 파일 업로드", type=["csv", "xlsx", "xls"])
            if uploaded is not None:
                try:
                    raw_df = read_uploaded_raw(uploaded.getvalue(), uploaded.name)
                    detected = detect_column_mapping(list(raw_df.columns))
                    cols = list(raw_df.columns)
                    with st.expander("컬럼 매핑 확인 (자동 감지됨)", expanded=any(v is None for v in detected.values())):
                        col_map = {}
                        for std_col, kr_label in [
                            ("Date", "날짜/일자"),
                            ("Open", "시가"),
                            ("High", "고가"),
                            ("Low", "저가"),
                            ("Close", "종가"),
                            ("Volume", "거래량"),
                        ]:
                            default_idx = cols.index(detected[std_col]) if detected[std_col] in cols else 0
                            col_map[std_col] = st.selectbox(f"{kr_label} ({std_col})", cols, index=default_idx)
                    df = normalize_ohlcv(raw_df, col_map)
                    asset_label = uploaded.name
                    st.success(
                        f"{len(df):,}거래일 로드 완료 ({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})"
                    )
                except Exception as exc:
                    st.error(f"파일 파싱 오류: {exc}")

        else:
            ticker = st.text_input("해외 종목 티커", value="NVDA", help="예: NVDA, AAPL, TSLA, QQQ, SPY")
            c1, c2 = st.columns(2)
            start_date = c1.date_input("시작일", value=default_start, key="yf_start")
            end_date = c2.date_input("종료일", value=pd.Timestamp.today().date(), key="yf_end")
            try:
                df = download_yfinance_data(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
                asset_label = ticker.upper()
                st.success(f"{asset_label} · {len(df):,}거래일 다운로드 완료")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.header("2. 매수·매도 지표 파라미터")
        buy_mode_label = st.radio(
            "매수 진입 방식",
            ["3단계 분할 매수 (B1 30% · B2 50% · B3 20%)", "단일 추세 매수 (B2 100%)"],
        )
        buy_mode = "staged" if "3단계" in buy_mode_label else "single"

        ema_len = st.slider("추세선 EMA 기간 (일)", 5, 60, int(st.session_state["ema_len"]), step=1)
        atr_mult = st.slider("ATR 트레일링 배수", 1.0, 5.0, float(st.session_state["atr_mult"]), step=0.1)
        rsi_os = st.slider("1차 과매도 매수 RSI 기준", 20.0, 45.0, float(st.session_state["rsi_os"]), step=1.0)
        rsi_ob = st.slider("1차 과열 매도 RSI 기준", 60.0, 85.0, float(st.session_state["rsi_ob"]), step=1.0)
        lookback = st.slider("최고가 기준 기간 (일)", 10, 40, int(st.session_state["lookback"]), step=1)

        st.divider()
        st.header("3. 자금 및 비용 설정")
        capital = st.number_input("초기 투자금", min_value=100_000, value=10_000_000, step=1_000_000)
        fee_pct = st.number_input("편도 수수료+슬리피지 (%)", min_value=0.0, max_value=1.0, value=0.15, step=0.05)

    if df is None or len(df) < 40:
        st.info("좌측 사이드바에서 국내 종목명을 검색하거나 HTS 엑셀/CSV 파일을 업로드해 주세요. (최소 40거래일 이상 권장)")
        return

    cfg = StrategyConfig(
        ema_len=ema_len,
        atr_mult=atr_mult,
        rsi_os=rsi_os,
        rsi_ob=rsi_ob,
        lookback=lookback,
        buy_mode=buy_mode,
        fee_rate=fee_pct / 100.0,
    )
    result_df, trades_df, metrics = run_backtest(df, cfg, initial_capital=float(capital))

    # ---------------- 상단 KPI 카드 ----------------
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "전략 총 수익률",
        f"{metrics['total_return']:+.2f}%",
        f"단순보유 대비 {metrics['total_return'] - metrics['bh_return']:+.2f}%p",
    )
    k2.metric("전략 최대낙폭 (MDD)", f"{metrics['mdd']:.2f}%", f"단순보유 {metrics['bh_mdd']:.2f}%", delta_color="inverse")
    k3.metric("샤프 비율", f"{metrics['sharpe']:.2f}", f"칼마 {metrics['calmar']:.2f}")
    k4.metric("승률 / 매매 사이클", f"{metrics['win_rate']:.1f}%", f"{metrics['cycles']}회 완료")
    k5.metric("최종 평가 자산", f"{metrics['final_equity']:,.0f}", f"CAGR {metrics['cagr']:+.2f}%")

    # ---------------- 메인 탭 ----------------
    tab_chart, tab_opt, tab_wf, tab_log = st.tabs(
        [
            "차트 & 매수·매도 시그널",
            "최적 변수 탐색 (Grid Search)",
            "워크포워드(Walk-Forward) 안정성 검증",
            "거래 내역 & 내보내기",
        ]
    )

    with tab_chart:
        st.plotly_chart(build_price_chart(result_df, trades_df, asset_label, cfg), use_container_width=True)

    with tab_opt:
        st.subheader("종목 맞춤형 최적 지표변수 자동 탐색")
        oc1, oc2, oc3, oc4 = st.columns(4)
        ema_candidates = oc1.multiselect("EMA 기간 후보", [10, 15, 20, 25, 30, 40, 50], default=[10, 15, 20, 30, 40])
        atr_candidates = oc2.multiselect("ATR 배수 후보", [1.5, 2.0, 2.5, 3.0, 3.5, 4.0], default=[1.5, 2.0, 2.5, 3.0, 3.5])
        rsi_candidates = oc3.multiselect("RSI 과열 후보", [65.0, 70.0, 75.0, 80.0], default=[70.0, 75.0])
        lb_candidates = oc4.multiselect("최고가 기간 후보", [14, 22, 30], default=[14, 22])

        oc5, oc6 = st.columns([2, 1])
        objective_label = oc5.selectbox(
            "최적화 기준",
            ["샤프 비율 최대화 (위험 대비 수익)", "칼마 비율 최대화 (MDD 방어 중시)", "총 수익률 최대화"],
        )
        obj_key = {
            "샤프 비율 최대화 (위험 대비 수익)": "sharpe",
            "칼마 비율 최대화 (MDD 방어 중시)": "calmar",
            "총 수익률 최대화": "total_return",
        }[objective_label]
        train_ratio = oc6.slider("학습/검증 분할 비율 (과적합 체크)", 0.5, 0.85, 0.70, step=0.05)

        if st.button("최적 변수 탐색 실행", type="primary"):
            if not (ema_candidates and atr_candidates and rsi_candidates and lb_candidates):
                st.warning("각 파라미터 후보를 1개 이상 선택해 주세요.")
            else:
                with st.spinner("모든 파라미터 조합을 백테스트하고 있습니다..."):
                    grid_df = run_grid_search(
                        df=df,
                        ema_list=ema_candidates,
                        atr_mult_list=atr_candidates,
                        rsi_ob_list=rsi_candidates,
                        lookback_list=lb_candidates,
                        rsi_os=rsi_os,
                        buy_mode=buy_mode,
                        fee_rate=fee_pct / 100.0,
                        initial_capital=float(capital),
                        objective=obj_key,
                        train_ratio=train_ratio,
                    )
                    st.session_state["grid_df"] = grid_df

        if "grid_df" in st.session_state:
            grid_df = st.session_state["grid_df"]
            best = grid_df.iloc[0]

            b1, b2 = st.columns([3, 1])
            b1.success(
                f"최적 조합: EMA={int(best['EMA'])}일, ATR배수={best['ATR배수']}, "
                f"RSI과열={best['RSI과열']}, 최고가기간={int(best['최고가기간'])}일 "
                f"→ 수익률 {best['전체수익률(%)']:+.2f}% / MDD {best['전체MDD(%)']:.2f}% / 샤프 {best['샤프비율']:.2f}"
            )
            if b2.button("이 최적 변수를 차트에 적용"):
                st.session_state["ema_len"] = int(best["EMA"])
                st.session_state["atr_mult"] = float(best["ATR배수"])
                st.session_state["rsi_ob"] = float(best["RSI과열"])
                st.session_state["lookback"] = int(best["최고가기간"])
                st.rerun()

            metric_for_map = {"sharpe": "샤프비율", "calmar": "칼마비율", "total_return": "전체수익률(%)"}[obj_key]
            st.plotly_chart(build_heatmap(grid_df, metric_for_map), use_container_width=True)

            st.markdown("#### 상위 15개 파라미터 조합 (학습·검증 구간 비교)")
            st.dataframe(grid_df.head(15), use_container_width=True, hide_index=True)

    with tab_wf:
        st.subheader("워크포워드(Walk-Forward) 전진 안정성 체크")
        st.caption(
            "최근 N년 데이터를 일정 개월 단위로 전진 이동하며 '과거 구간에서 찾은 최적 변수가 다음 미경험 구간에서도 통하는지' 검증합니다."
        )

        wc1, wc2, wc3, wc4 = st.columns(4)
        wf_years = wc1.selectbox("검증 대상 최근 기간", [2, 3, 4, 5], index=1, format_func=lambda x: f"최근 {x}년")
        wf_train_m = wc2.selectbox("학습 구간 길이", [6, 12, 18], index=1, format_func=lambda x: f"{x}개월")
        wf_test_m = wc3.selectbox("이동·검증 보폭", [3, 6], index=1, format_func=lambda x: f"{x}개월")
        wf_obj_label = wc4.selectbox(
            "Fold별 최적화 기준",
            ["샤프 비율", "칼마 비율", "총 수익률"],
            key="wf_obj",
        )
        wf_obj_key = {"샤프 비율": "sharpe", "칼마 비율": "calmar", "총 수익률": "total_return"}[wf_obj_label]

        if st.button("워크포워드 안정성 검증 실행", type="primary"):
            if not (ema_candidates and atr_candidates and rsi_candidates and lb_candidates):
                st.warning("먼저 '최적 변수 탐색' 탭에서 파라미터 후보를 1개 이상 선택해 주세요.")
            else:
                try:
                    with st.spinner("6개월 단위로 이동하며 전진 검증을 수행하고 있습니다..."):
                        folds_df, oos_curve_df, wf_summary = run_walk_forward(
                            df=df,
                            ema_list=ema_candidates,
                            atr_mult_list=atr_candidates,
                            rsi_ob_list=rsi_candidates,
                            lookback_list=lb_candidates,
                            rsi_os=rsi_os,
                            buy_mode=buy_mode,
                            fee_rate=fee_pct / 100.0,
                            initial_capital=float(capital),
                            objective=wf_obj_key,
                            train_months=wf_train_m,
                            test_months=wf_test_m,
                            recent_years=wf_years,
                        )
                        st.session_state["wf_result"] = (folds_df, oos_curve_df, wf_summary)
                except Exception as exc:
                    st.error(str(exc))

        if "wf_result" in st.session_state:
            folds_df, oos_curve_df, wf_summary = st.session_state["wf_result"]
            rec = wf_summary["recommended"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("안정성 진단", wf_summary["stability_grade"], f"총 {wf_summary['fold_count']}개 Fold 검증")
            m2.metric(
                "OOS 연결 누적 수익률",
                f"{wf_summary['oos_total_return']:+.2f}%",
                f"단순보유 {wf_summary['bh_total_return']:+.2f}%",
            )
            m3.metric(
                "OOS 누적 MDD",
                f"{wf_summary['oos_mdd']:.2f}%",
                f"단순보유 {wf_summary['bh_mdd']:.2f}%",
                delta_color="inverse",
            )
            m4.metric(
                "검증 플러스 구간 비율",
                f"{wf_summary['positive_fold_ratio']:.1f}%",
                f"평균 OOS 샤프 {wf_summary['avg_oos_sharpe']:.2f}",
            )

            r1, r2 = st.columns([3, 1])
            r1.info(
                f"워크포워드 추천 실전 변수 (전 구간 중앙값): "
                f"EMA={rec['ema_len']}일, ATR배수={rec['atr_mult']}, "
                f"RSI과열={rec['rsi_ob']}, 최고가기간={rec['lookback']}일 "
                f"(EMA 편차 ±{wf_summary['ema_std']}, ATR 편차 ±{wf_summary['atr_std']})"
            )
            if r2.button("추천 실전 변수를 차트에 적용"):
                st.session_state["ema_len"] = rec["ema_len"]
                st.session_state["atr_mult"] = rec["atr_mult"]
                st.session_state["rsi_ob"] = rec["rsi_ob"]
                st.session_state["lookback"] = rec["lookback"]
                st.rerun()

            st.plotly_chart(build_walk_forward_chart(folds_df, oos_curve_df), use_container_width=True)
            st.markdown("#### 구간(Fold)별 상세 검증 결과")
            st.dataframe(folds_df, use_container_width=True, hide_index=True)

    with tab_log:
        st.subheader("체결 거래 내역")
        if trades_df.empty:
            st.info("현재 파라미터 조건에서는 발생한 매매 신호가 없습니다.")
        else:
            disp = trades_df.copy()
            disp["Date"] = pd.to_datetime(disp["Date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(disp, use_container_width=True, hide_index=True)

            csv_bytes = disp.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "거래 내역 CSV 다운로드",
                data=csv_bytes,
                file_name=f"{asset_label}_trades.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
