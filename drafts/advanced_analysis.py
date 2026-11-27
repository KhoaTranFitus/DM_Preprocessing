import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.diagnostic import acorr_ljungbox

from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import PhillipsPerron
from scipy.stats import boxcox

from statsmodels.tsa.seasonal import seasonal_decompose, STL

# Phần a chọn dữ liệu chuỗi thời gian - AAPL stock between 2020 and 2025
#1. Xử lý khoảng trống và nội suy so sánh

## xử lí MCAR missing completely at ramdom
# data = yf.download (
#     tickers = 'AAPL',
#     start = '2020-01-01',
#     end = '2025-01-01',
#     interval = "1d",
#     auto_adjust=True,
#     prepost= False,
#     actions=True,
#     threads=True

# )

# series = data['Close'].dropna()
# num_missing = int(len(series)*0.05)

# missing_idx = np.random.choice(series.index, size=num_missing,replace=False)
# series_na = series.copy()
# series_na.loc[missing_idx] = np.nan


# series_ff = series_na.copy()
# series_ff = series_ff.ffill()

# series_linear = series_na.copy()
# series_linear = series_linear.interpolate(method='linear')

# series_poly = series_na.copy()
# series_poly = series_poly.interpolate(method='polynomial',order=2)

# series_spline = series_na.copy()
# series_spline = series_spline.interpolate(method='spline',order=3)

# fig, axes = plt.subplots(2,2, figsize = (15,10))
# axes[0,0].legend()
# zoom = slice('2020-01-01', '2021-04-01')

# series.loc[zoom].plot(ax=axes[0, 0], label='Gốc', color='gray', alpha=0.4)
# series.loc[zoom].plot(ax=axes[0, 1], label='Gốc', color='gray', alpha=0.4)
# series.loc[zoom].plot(ax=axes[1, 0], label='Gốc', color='gray', alpha=0.4)
# series.loc[zoom].plot(ax=axes[1, 1], label='Gốc', color='gray', alpha=0.4)

# series_ff.loc[zoom].plot(ax=axes[0, 0], label='Forward Fill', color='red')
# axes[0,0].legend()
# series_linear.loc[zoom].plot(ax = axes[0,1], label='Linear',color ='green')
# axes[0,1].legend()
# series_poly.loc[zoom].plot(ax= axes[1,0], label='Poly',color = 'blue')
# axes[1,0].legend()
# series_spline.loc[zoom].plot(ax= axes[1,1], label='Poly',color = 'black')
# axes[1,1].legend()
# plt.tight_layout()
# plt.show()


# # Gom 4 kết quả nội suy của bạn vào 1 dictionary để chạy vòng lặp cho code gọn
# interpolated_data = {
#     'Forward Fill': series_ff,
#     'Linear': series_linear,
#     'Polynomial (deg=2)': series_poly,
#     'Cubic Spline': series_spline
# }

# # Lấy giá trị thực tế CHỈ tại các điểm cố tình làm khuyết
# y_true = series.loc[missing_idx]

# results = []

# for name, series_pred in interpolated_data.items():
#     # 1. Trích xuất giá trị dự đoán tại đúng các vị trí bị khuyết
#     y_pred = series_pred.loc[missing_idx]
    
#     # 2. Tính MAE và RMSE
#     mae = mean_absolute_error(y_true, y_pred)
#     rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
#     # 3. Tính phần dư (Residual) tại các điểm khuyết
#     residuals = y_true - y_pred
    
#     # 4. Kiểm định Ljung-Box (chọn lags=10 là mức phổ biến)
#     # Hàm này trả về DataFrame, ta lấy cột lb_pvalue ở lag cuối cùng
#     lb_test = acorr_ljungbox(residuals, lags=[10])
#     p_value = lb_test['lb_pvalue'].iloc[0]
    
#     # 5. Lưu vào danh sách
#     results.append({
#         'Method': name,
#         'MAE': mae,
#         'RMSE': rmse,
#         'Ljung-Box p-value': p_value
#     })

# # Chuyển thành DataFrame để hiển thị cho đẹp
# results_df = pd.DataFrame(results)
# print(results_df)

#2. Kiểm đinh tính dừng
# def check_stationarity(series):
#     adf_p_value = adfuller(series)[1]  # hàm này trả về tập hợp nhiều kết quả, p_value nằm ở vị trí số 1
#     kpss_p_value = kpss(series)[1]

#     pp = PhillipsPerron(series)
#     pp_p_value = pp.pvalue

#     print (f"ADF p-value: {adf_p_value:.4f}")
#     print (f"KPSS p-value: {kpss_p_value:.4f}")
#     print (f"PP p-value: {pp_p_value:.4f}")

#     # Đánh giá tính dừng dựa trên ngưỡng ý nghĩa 0.05
#     # ADF và PP (H0: Không dừng): p-value < 0.05 -> Bác bỏ H0 -> Dừng
#     # KPSS (H0: Dừng): p-value > 0.05 -> Không đủ cơ sở bác bỏ H0 -> Dừng
#     is_stationary = (adf_p_value < 0.05) and (pp_p_value < 0.05) and (kpss_p_value > 0.05)
    
#     if is_stationary:
#         print("=> Kết luận: Chuỗi DỪNG.")
#         return True
#     else:
#         print("=> Kết luận: Chuỗi KHÔNG DỪNG.")
#         return False




if __name__ == "__main__":
    

    file_path = 'apple_stock_5_years.csv'
    col_name = 'Close'

    try:
        df = pd.read_csv(file_path, skiprows=[1,2])
        real_series = pd.to_numeric(df[col_name], errors='coerce').dropna()

        print(f"Dang kiem tra cột: {col_name}")
        # check_stationarity(real_series)
    except FileNotFoundError:
        print(f"Loi: khong thay file '{file_path}'")
    except KeyError:
        print(f"Loi: khong thay cot '{col_name}")

# print("\n--- 1. Kiểm tra Sai phân bậc 1 ---")
# series_diff1 = real_series.diff().dropna()
# is_stat = check_stationarity(series_diff1)

# if not is_stat:
#     print("\n--- 2. Kiểm tra Sai phân bậc 2 ---")
#     series_diff2 = real_series.diff().diff().dropna()
#     is_stat = check_stationarity(series_diff2)

# if not is_stat:
#     print("\n--- 3. Kiểm tra Logarithm ---")
#     # Lưu ý: Hàm np.log chỉ chạy khi toàn bộ dữ liệu > 0
#     series_log = np.log(real_series).dropna()
#     is_stat = check_stationarity(series_log)

# if not is_stat:
#     print("\n--- 4. Kiểm tra Boxcox ---")
#     series_bc = boxcox(real_series)[0]
#     is_stat = check_stationarity(series_bc)


#3. Phân rã chuỗi thời gian
res_add = seasonal_decompose(real_series, model='additive',period =252)
res_mult = seasonal_decompose(real_series, model = 'multiplicative',period =252)
res_stl = STL(real_series,period =252).fit()
res_add.resid.dropna()

add = np.var(res_add.resid.dropna())/np.var(real_series)
mul = np.var(res_mult.resid.dropna())/np.var(real_series)
stl = np.var(res_stl.resid.dropna())/np.var(real_series)


min_res = min (add, mul, stl);
if min_res == add:
    print(f"Phân ra Additive cho kết quả tốt nhất: '{min_res}'")
if min_res == mul:
    print(f"Phân ra multipicative cho kết quả tốt nhất: '{min_res}'")
if min_res == stl:
    print(f"Phân ra STL cho kết quả tốt nhất: '{min_res}'")

deseasonalized_series = real_series - res_stl.seasonal
detrended_series = real_series - res_stl.trend
