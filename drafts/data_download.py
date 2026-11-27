import pandas as pd
import yfinance as yf

data = yf.download (
    tickers = "AAPL",
    start = "2020-01-01",
    end = "2025-01-01",
    interval = "1d",
    auto_adjust=True,
    prepost= False,
    actions=True,
    threads=True
)
data.to_csv("apple_stock_5_years.csv", index=True)