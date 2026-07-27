import yfinance as yf

tickers = [
    "JUNIORBEES.NS",   # sanity check only, not a bond
    "SHY",             # 1-3 year US Treasury ETF
    "IEF",             # 7-10 year US Treasury ETF
    "TLT",             # 20+ year US Treasury ETF
]

for ticker in tickers:
    print(f"\n{'=' * 60}")
    print(f"Testing: {ticker}")
    print("=" * 60)

    data = yf.download(
        ticker,
        start="2010-01-01",
        end="2026-01-01",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        print("No data downloaded.")
        continue

    print(f"Rows:  {len(data)}")
    print(f"Start: {data.index.min()}")
    print(f"End:   {data.index.max()}")