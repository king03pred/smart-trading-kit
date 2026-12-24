"""
3단계 스마트 매도 지표(Smart Sell System) 파이썬 구현 및 백테스트 스크립트

필요 패키지 설치:
    pip install yfinance pandas numpy matplotlib

실행 예시:
    python smart_sell_backtest.py --ticker 005930.KS --start 2022-01-01
    python smart_sell_backtest.py --ticker NVDA --start 2022-01-01 --atr-mult 3.0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    ema_len: int = 20
    rsi_len: int = 14
    rsi_ob: float = 70.0
    vol_ma_len: int = 20
    vol_mult: float = 1.2
    atr_len: int = 14
    atr_mult: float = 2.5
    lookback: int = 22
    sell1_ratio: float = 0.30  # 1차 과열 분할매도 비중
    sell2_ratio: float = 0.50  # 2차 추세이탈 잔여물량 매도 비중
    fee_rate: float = 0.0015   # 편도 수수료 + 슬리피지 (0.15%)


def configure_korean_font() -> None:
    """OS별 한글 폰트를 자동 탐지하여 matplotlib에 설정합니다."""
    candidates = [
        "Malgun Gothic",
        "AppleGothic",
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False


def fetch_ohlcv(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """yfinance에서 일봉 OHLCV 데이터를 다운로드하고 컬럼을 정규화합니다."""
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"'{ticker}' 종목의 데이터를 불러오지 못했습니다. 티커와 기간을 확인하세요.")

    # yfinance 최신 버전의 MultiIndex 컬럼 평탄화
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {missing}")

    return df[required].dropna().copy()


def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """20일 EMA, RSI(Wilder), MACD, ATR 트레일링 스톱 및 3단계 매도 신호를 계산합니다."""
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    open_ = data["Open"]
    volume = data["Volume"]

    # 1. 추세선 (20일 EMA)
    data["EMA20"] = close.ewm(span=cfg.ema_len, adjust=False).mean()

    # 2. RSI (Wilder 방식 - TradingView ta.rsi와 동일)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / cfg.rsi_len, min_periods=cfg.rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / cfg.rsi_len, min_periods=cfg.rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    data["RSI"] = 100.0 - (100.0 / (1.0 + rs))
    data["RSI"] = data["RSI"].fillna(50.0)

    # 3. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # 4. 거래량 20일 이동평균
    data["Vol_MA"] = volume.rolling(cfg.vol_ma_len).mean()

    # 5. ATR (Wilder 방식)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR"] = tr.ewm(alpha=1.0 / cfg.atr_len, min_periods=cfg.atr_len, adjust=False).mean()

    # 6. 샹들리에 청산선 (상승 시에만 따라 올라가는 ATR 트레일링 스톱)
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

    # 7. 진입 및 3단계 매도 시그널
    data["Buy_Signal"] = (
        (close > data["EMA20"])
        & (close.shift(1) <= data["EMA20"].shift(1))
        & (data["MACD"] > data["MACD_Signal"])
    )

    data["Sell1"] = (
        (data["RSI"] < cfg.rsi_ob)
        & (data["RSI"].shift(1) >= cfg.rsi_ob)
        & (close < open_)
        & (volume > data["Vol_MA"] * cfg.vol_mult)
    )

    data["Sell2"] = (
        (close < data["EMA20"])
        & (close.shift(1) >= data["EMA20"].shift(1))
        & (data["MACD"] < data["MACD_Signal"])
    )

    data["Sell3"] = (close < prev_trail) & (close.shift(1) >= prev_trail)

    return data


def run_backtest(
    data: pd.DataFrame,
    cfg: StrategyConfig,
    initial_capital: float = 10_000_000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    종가 기준 3단계 분할 매도 백테스트를 실행합니다.
    - 진입: 미보유 상태에서 Buy_Signal 발생 시 전액 매수
    - 1단계(S1): 과열 신호 시 현재 보유 수량의 30% 매도 (사이클당 1회)
    - 2단계(S2): 추세 이탈 시 잔여 수량의 50% 매도 (사이클당 1회)
    - 3단계(EXIT): ATR 트레일링 스톱 이탈 시 잔여 전량 청산
    """
    cash = initial_capital
    shares = 0.0
    avg_entry_price = 0.0
    s1_used = False
    s2_used = False
    cycle_cost = 0.0
    cycle_proceeds = 0.0

    equity_curve: List[float] = []
    trades: List[dict] = []
    cycle_returns: List[float] = []

    for dt, row in data.iterrows():
        price = float(row["Close"])

        # 미보유 상태 -> 진입 체크
        if shares == 0.0:
            if bool(row["Buy_Signal"]):
                invest_cash = cash
                buy_shares = (invest_cash * (1.0 - cfg.fee_rate)) / price
                shares = buy_shares
                cash = 0.0
                avg_entry_price = price
                cycle_cost = invest_cash
                cycle_proceeds = 0.0
                s1_used = False
                s2_used = False
                trades.append(
                    {
                        "Date": dt,
                        "Action": "BUY",
                        "Price": price,
                        "Shares": buy_shares,
                        "Return_Pct": 0.0,
                    }
                )
        else:
            # 3단계(최종 청산)를 최우선으로 평가
            if bool(row["Sell3"]):
                proceeds = shares * price * (1.0 - cfg.fee_rate)
                cash += proceeds
                cycle_proceeds += proceeds
                ret_pct = (price / avg_entry_price - 1.0) * 100.0
                trades.append(
                    {
                        "Date": dt,
                        "Action": "EXIT (S3)",
                        "Price": price,
                        "Shares": shares,
                        "Return_Pct": ret_pct,
                    }
                )
                if cycle_cost > 0:
                    cycle_returns.append((cycle_proceeds / cycle_cost - 1.0) * 100.0)
                shares = 0.0

            else:
                # 1단계 과열 분할매도 (30%)
                if bool(row["Sell1"]) and not s1_used and shares > 0:
                    sell_qty = shares * cfg.sell1_ratio
                    proceeds = sell_qty * price * (1.0 - cfg.fee_rate)
                    cash += proceeds
                    cycle_proceeds += proceeds
                    shares -= sell_qty
                    s1_used = True
                    trades.append(
                        {
                            "Date": dt,
                            "Action": "SELL1 (30%)",
                            "Price": price,
                            "Shares": sell_qty,
                            "Return_Pct": (price / avg_entry_price - 1.0) * 100.0,
                        }
                    )

                # 2단계 추세이탈 본매도 (잔여의 50%)
                if bool(row["Sell2"]) and not s2_used and shares > 0:
                    sell_qty = shares * cfg.sell2_ratio
                    proceeds = sell_qty * price * (1.0 - cfg.fee_rate)
                    cash += proceeds
                    cycle_proceeds += proceeds
                    shares -= sell_qty
                    s2_used = True
                    trades.append(
                        {
                            "Date": dt,
                            "Action": "SELL2 (50%)",
                            "Price": price,
                            "Shares": sell_qty,
                            "Return_Pct": (price / avg_entry_price - 1.0) * 100.0,
                        }
                    )

        equity_curve.append(cash + shares * price)

    result_df = data.copy()
    result_df["Strategy_Equity"] = equity_curve
    result_df["BuyHold_Equity"] = initial_capital * (result_df["Close"] / result_df["Close"].iloc[0])

    trades_df = pd.DataFrame(trades)
    metrics = compute_metrics(result_df, cycle_returns, initial_capital)
    return result_df, trades_df, metrics


def compute_metrics(
    result_df: pd.DataFrame,
    cycle_returns: List[float],
    initial_capital: float,
) -> dict:
    """전략 및 단순 보유(Buy & Hold)의 수익률·MDD·샤프비율·승률을 집계합니다."""
    strat = result_df["Strategy_Equity"]
    bh = result_df["BuyHold_Equity"]

    days = max((result_df.index[-1] - result_df.index[0]).days, 1)
    years = days / 365.25

    strat_total = (strat.iloc[-1] / initial_capital - 1.0) * 100.0
    bh_total = (bh.iloc[-1] / initial_capital - 1.0) * 100.0

    strat_cagr = ((strat.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    bh_cagr = ((bh.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    strat_mdd = ((strat / strat.cummax()) - 1.0).min() * 100.0
    bh_mdd = ((bh / bh.cummax()) - 1.0).min() * 100.0

    daily_ret = strat.pct_change().dropna()
    sharpe = (
        (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)
        if daily_ret.std() > 0
        else 0.0
    )

    wins = [r for r in cycle_returns if r > 0]
    losses = [r for r in cycle_returns if r <= 0]
    win_rate = (len(wins) / len(cycle_returns) * 100.0) if cycle_returns else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    return {
        "strategy_total_return_pct": round(strat_total, 2),
        "buyhold_total_return_pct": round(bh_total, 2),
        "strategy_cagr_pct": round(strat_cagr, 2),
        "buyhold_cagr_pct": round(bh_cagr, 2),
        "strategy_mdd_pct": round(strat_mdd, 2),
        "buyhold_mdd_pct": round(bh_mdd, 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "completed_cycles": len(cycle_returns),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else None,
        "final_equity": round(float(strat.iloc[-1]), 0),
    }


def plot_backtest(
    result_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    ticker: str,
    metrics: dict,
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """주가·매도 시그널·RSI·누적 수익률 비교 차트를 그립니다."""
    configure_korean_font()

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(14, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0, 1.5]},
    )

    # 1. 주가 + EMA20 + ATR 트레일링 스톱 + 매매 마커
    ax1.plot(result_df.index, result_df["Close"], label="종가", color="#2575fc", linewidth=1.6)
    ax1.plot(result_df.index, result_df["EMA20"], label="20일 EMA", color="#228a49", linewidth=1.3, alpha=0.9)
    ax1.plot(
        result_df.index,
        result_df["Trail_Stop"],
        label="ATR 트레일링 스톱",
        color="#d97706",
        linestyle="--",
        linewidth=1.2,
    )

    if not trades_df.empty:
        marker_styles = {
            "BUY": ("^", "#16a34a", "매수 진입", 70),
            "SELL1 (30%)": ("v", "#eab308", "1차 과열 분할매도", 75),
            "SELL2 (50%)": ("v", "#f97316", "2차 추세이탈 매도", 80),
            "EXIT (S3)": ("X", "#dc2626", "3차 최종 청산", 85),
        }
        for action, (marker, color, label, size) in marker_styles.items():
            sub = trades_df[trades_df["Action"] == action]
            if not sub.empty:
                ax1.scatter(
                    sub["Date"],
                    sub["Price"],
                    marker=marker,
                    color=color,
                    s=size,
                    zorder=5,
                    label=label,
                    edgecolors="white",
                    linewidths=0.6,
                )

    ax1.set_title(
        f"[{ticker}] 3단계 스마트 매도 지표 백테스트 "
        f"(전략 {metrics['strategy_total_return_pct']:+.2f}% vs 단순보유 {metrics['buyhold_total_return_pct']:+.2f}%)",
        fontsize=13,
        pad=10,
    )
    ax1.set_ylabel("가격")
    ax1.legend(loc="upper left", ncol=4, fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # 2. RSI(14)
    ax2.plot(result_df.index, result_df["RSI"], label="RSI(14)", color="#6366f1", linewidth=1.2)
    ax2.axhline(70, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="과열 기준(70)")
    ax2.axhline(30, color="#16a34a", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.5)

    # 3. 누적 자산 곡선 비교
    ax3.plot(result_df.index, result_df["Strategy_Equity"], label="3단계 매도 전략", color="#2575fc", linewidth=1.8)
    ax3.plot(result_df.index, result_df["BuyHold_Equity"], label="단순 보유 (Buy & Hold)", color="#6b7280", linestyle="--", linewidth=1.4)
    ax3.set_ylabel("자산 평가액")
    ax3.set_xlabel("날짜")
    ax3.legend(loc="upper left", fontsize=9)
    ax3.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"차트 저장 완료: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def print_summary(ticker: str, metrics: dict, trades_df: pd.DataFrame) -> None:
    print("\n" + "=" * 56)
    print(f" [{ticker}] 3단계 스마트 매도 지표 백테스트 결과")
    print("=" * 56)
    print(f" 전략 총 수익률   : {metrics['strategy_total_return_pct']:+.2f}% (CAGR {metrics['strategy_cagr_pct']:+.2f}%)")
    print(f" 단순보유 수익률  : {metrics['buyhold_total_return_pct']:+.2f}% (CAGR {metrics['buyhold_cagr_pct']:+.2f}%)")
    print(f" 전략 MDD         : {metrics['strategy_mdd_pct']:.2f}% (단순보유 MDD: {metrics['buyhold_mdd_pct']:.2f}%)")
    print(f" 샤프 비율        : {metrics['sharpe_ratio']:.2f}")
    print(f" 완료 매매 사이클 : {metrics['completed_cycles']}회 | 승률: {metrics['win_rate_pct']:.1f}%")
    if metrics["profit_factor"] is not None:
        print(f" 손익비(PF)       : {metrics['profit_factor']:.2f}")
    print(f" 최종 평가 자산   : {metrics['final_equity']:,.0f}")
    print("=" * 56)

    if not trades_df.empty:
        print("\n[최근 거래 내역 10건]")
        recent = trades_df.tail(10).copy()
        recent["Date"] = pd.to_datetime(recent["Date"]).dt.strftime("%Y-%m-%d")
        recent["Price"] = recent["Price"].map(lambda x: f"{x:,.2f}")
        recent["Return_Pct"] = recent["Return_Pct"].map(lambda x: f"{x:+.2f}%")
        print(recent[["Date", "Action", "Price", "Return_Pct"]].to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3단계 스마트 매도 지표 백테스트")
    parser.add_argument("--ticker", type=str, default="005930.KS", help="종목 티커 (예: 005930.KS, NVDA, AAPL)")
    parser.add_argument("--start", type=str, default="2022-01-01", help="시작일 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="종료일 (YYYY-MM-DD, 기본값: 오늘)")
    parser.add_argument("--capital", type=float, default=10_000_000.0, help="초기 투자금 (기본: 1,000만원)")
    parser.add_argument("--atr-mult", type=float, default=2.5, help="ATR 트레일링 스톱 배수 (기본: 2.5)")
    parser.add_argument("--fee", type=float, default=0.0015, help="편도 수수료+슬리피지 비율 (기본: 0.0015)")
    parser.add_argument("--save-chart", type=str, default="smart_sell_backtest.png", help="차트 이미지 저장 경로")
    parser.add_argument("--no-show", action="store_true", help="차트 창을 띄우지 않고 파일로만 저장")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = StrategyConfig(atr_mult=args.atr_mult, fee_rate=args.fee)

    df = fetch_ohlcv(args.ticker, start=args.start, end=args.end)
    enriched = compute_indicators(df, cfg)
    result_df, trades_df, metrics = run_backtest(enriched, cfg, initial_capital=args.capital)

    print_summary(args.ticker, metrics, trades_df)
    plot_backtest(
        result_df,
        trades_df,
        ticker=args.ticker,
        metrics=metrics,
        save_path=args.save_chart,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
