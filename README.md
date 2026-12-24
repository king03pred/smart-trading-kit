# 3단계 스마트 매수·매도 지표 & 자동 알림 키트

## 포함 파일
- `smart_sell_dashboard.py` : Streamlit 인터랙티브 대시보드 (국내 종목명 검색 · HTS 엑셀/CSV · 워크포워드 검증)
- `telegram_alert_bot.py` : 일봉 CSV 누적 갱신 + state.json 비교 + 매수/매도/변수변경 텔레그램 알림 봇
- `.github/workflows/daily_scan.yml` : 평일 16:10(KST) GitHub Actions 자동 실행 및 상태 커밋
- `watchlist.json` : 관심종목 목록 (6자리 숫자=국내 KRX, 영문 티커=해외 yfinance)
- `requirements.txt` : 필수 파이썬 패키지 목록
- `smart_sell_backtest.py` : 터미널 단독 백테스트 스크립트

## 1. 로컬 실행
```bash
pip install -r requirements.txt
streamlit run smart_sell_dashboard.py
```

## 2. 텔레그램 봇 로컬 테스트
```bash
python telegram_alert_bot.py --dry-run --always-notify
```

## 3. GitHub Actions + Streamlit Cloud 배포
1. 이 폴더의 모든 파일(`.github/workflows/daily_scan.yml` 포함)을 본인 GitHub 저장소에 업로드합니다.
2. GitHub 저장소 `Settings > Secrets and variables > Actions`에 아래 시크릿을 등록합니다.
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
   - (선택) `WATCHLIST_JSON`
3. https://share.streamlit.io 에서 저장소를 연결하고 `Main file path`를 `smart_sell_dashboard.py`로 지정해 배포합니다.
