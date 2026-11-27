import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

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
## time plot
# data['Close'].plot()

# # ACF and PACF
# time_series = data['Close'].dropna()

# n = len (time_series)
# max_lags = int( min(10*np.log10(n), n/5))

# fig, axes = plt.subplots(1,2, figsize=(10, 5))

# plot_acf(time_series, lags=max_lags, ax = axes[0])
# axes[0].set_title(f'Autocorrelation Function (ACF) - Lags: {max_lags}')

# plot_pacf(time_series, lags=max_lags, ax=axes[1])
# axes[1].set_title(f'Partial Autocorrelation Function (PACF) - Lags: {max_lags}')


# Rolling statistics
time_series = data['Close'].squeeze().dropna()

# 2. Tạo không gian vẽ gồm 2 đồ thị (2 hàng, 1 cột)
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 10))

# --- ĐỒ THỊ 1: TRUNG BÌNH TRƯỢT (ROLLING MEAN) ---
# Vẽ dữ liệu gốc làm nền (mờ 50%)
time_series.plot(ax=axes[0], label='Original Close Price', alpha=0.5, color='gray')

# Vòng lặp tính và vẽ Rolling Mean
windows = [7, 30, 90]
for w in windows:
    time_series.rolling(window=w).mean().plot(ax=axes[0], label=f'Mean {w} days')

axes[0].set_title('Rolling Mean (Trend)')
axes[0].legend()

# --- ĐỒ THỊ 2: ĐỘ LỆCH CHUẨN TRƯỢT (ROLLING STD) ---
# Vẽ dữ liệu gốc làm nền
time_series.plot(ax=axes[1], label='Original Close Price', alpha=0.5, color='gray')

# Vòng lặp tính và vẽ Rolling Std
for w in windows:
    time_series.rolling(window=w).std().plot(ax=axes[1], label=f'Std {w} days')

axes[1].set_title('Rolling Standard Deviation (Volatility)')
axes[1].legend()

# Hiển thị
plt.tight_layout()
plt.legend()
plt.show()