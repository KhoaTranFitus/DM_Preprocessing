"""Tải dữ liệu GỐC một lần bằng yfinance rồi lưu CSV để đưa lên Hugging Face.

Script này KHÔNG chạy khi build Jupyter Book (yfinance không nằm trong danh sách thư viện của đề);
notebook chỉ đọc lại 2 file CSV từ Hugging Face: khoatran1836/aapl-timeseries-2020-2024.
Chạy:  pip install yfinance  &&  python scripts/download_data.py
"""
import pandas as pd
import yfinance as yf

START, END = "2020-01-01", "2025-01-01"

# 1) Giá AAPL (dùng cho mục 1 – 8)
aapl = yf.download(tickers="AAPL", start=START, end=END, interval="1d", auto_adjust=True, actions=True)
aapl.to_csv("apple_stock_5_years.csv")

# 2) Dữ liệu nhiều biến (dùng cho mục 9 – Granger)
tickers = ["AAPL", "NVDA", "^GSPC", "^VIX", "^TNX"]
raw = yf.download(tickers, start=START, end=END, auto_adjust=True)
close = raw["Close"]
multi = pd.DataFrame({
    "AAPL": close["AAPL"],
    "NVDA": close["NVDA"],
    "SP500": close["^GSPC"],
    "VIX": close["^VIX"],
    "TNX": close["^TNX"],
    "AAPL_Vol": raw["Volume"]["AAPL"],
}).dropna()
multi.to_csv("multivariate_5y.csv")
print("Đã lưu 2 file CSV:", aapl.shape, multi.shape)
