# Báo cáo tổng kết

## TÓM TẮT

Đồ án đánh giá ảnh hưởng của tiền xử lý đến chất lượng dữ liệu và hiệu quả mô hình trên hai loại dữ liệu, bằng các so sánh có kiểm soát và kiểm định thống kê. Phần A dùng chuỗi giá đóng cửa AAPL 2020–2024 (1.258 phiên): so sánh năm phương pháp nội suy, kiểm định tính dừng bằng ADF, KPSS và Phillips–Perron, phân rã STL, phát hiện dị thường bằng ba phương pháp, dự báo bằng Random Forest và kiểm định nhân quả Granger. Phần B dùng 49.582 review IMDB sau khi xóa trùng: chuẩn hóa văn bản, so sánh bốn cách tokenization, loại stop-word, stemming và lemmatization, vector hóa BoW, TF-IDF, Word2Vec và Sentence Transformer.

Kết quả cho thấy biến đổi chuỗi về log-return là bước quan trọng nhất của Phần A: bỏ bước này làm MAE dự báo tăng 9,3 lần, trong khi mô hình tốt nhất chỉ hơn baseline naive 0,44%. Ở Phần B, pipeline chuẩn hóa → bỏ stop-word → TF-IDF 1–2-gram → Linear SVM đạt 89,90%, cao hơn embedding MiniLM 8,1 điểm; stemming không cải thiện kết quả. Bài học chung: không có bước tiền xử lý luôn tốt, mỗi lựa chọn cần được kiểm chứng bằng thực nghiệm trên đúng bài toán.

***Từ khóa:** tiền xử lý dữ liệu, chuỗi thời gian, văn bản, AAPL, IMDB.*

## CHƯƠNG 1. GIỚI THIỆU VÀ THIẾT KẾ THỰC NGHIỆM

### 1.1. Mục tiêu và phạm vi

Đồ án đánh giá ảnh hưởng của tiền xử lý đến chất lượng dữ liệu và hiệu quả mô hình thông qua so sánh các kỹ thuật trên cùng điều kiện thực nghiệm.

Đồ án khảo sát ảnh hưởng của tiền xử lý đối với hai dạng dữ liệu: chuỗi thời gian và văn bản. Phần A tập trung vào giá cổ phiếu AAPL (Apple), từ khảo sát, biến đổi chuỗi đến dự báo. Phần B sử dụng dữ liệu đánh giá phim IMDB để nghiên cứu biểu diễn văn bản và phân loại cảm xúc.

### 1.2. Tập dữ liệu và nguồn lưu trữ

| Tập dữ liệu | Mô tả |
|---|---|
| AAPL (2020–2024) | 1.258 phiên giao dịch; giá đóng cửa điều chỉnh và dữ liệu đa biến tài chính. Nguồn: Yahoo Finance; lưu dạng CSV trên Hugging Face. |
| IMDB | 50.000 review có nhãn tích cực/tiêu cực (25.000/25.000 theo bản gốc); sau khi xóa 418 review trùng, chia lại train 24.791 / test 24.791. Nguồn: Stanford NLP; tải qua Hugging Face. |

- Mã nguồn: [GitHub – DM_Preprocessing](https://github.com/KhoaTranFitus/DM_Preprocessing)
- Jupyter Book: [khoatranfitus.github.io/DM_Preprocessing](https://khoatranfitus.github.io/DM_Preprocessing/)
- Dữ liệu AAPL: [Hugging Face – aapl-timeseries-2020-2024](https://huggingface.co/datasets/khoatran1836/aapl-timeseries-2020-2024)

### 1.3. Môi trường và khả năng tái lập

Thực nghiệm được triển khai bằng Python trong Jupyter Notebook, sử dụng pandas, NumPy, SciPy, statsmodels, scikit-learn và các thư viện xử lý văn bản. Các phiên bản thư viện được quản lý trong requirements.txt. Cả hai phần cố định seed = 42. Phần A dùng dữ liệu CSV đã lưu trên Hugging Face thay vì tải lại từ Yahoo Finance; Phần B lưu embedding MiniLM vào `data/embeddings/` để không phải mã hóa lại. Khi chạy lại, các kết quả trùng khớp, riêng K-Means trên embedding có thể lệch ở chữ số thập phân thứ tư do tính toán song song. Jupyter Book được triển khai bằng GitHub Actions lên GitHub Pages.

### 1.4. Quy trình và tiêu chí đánh giá

MAE đo sai số tuyệt đối trung bình; RMSE nhấn mạnh sai số lớn. Cả hai càng nhỏ càng tốt.

$$\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}\left|y_i-\hat{y}_i\right|,\qquad \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_i-\hat{y}_i\right)^2}$$

Quy trình gồm khảo sát, tiền xử lý, trích xuất đặc trưng, xây dựng mô hình và đánh giá. Phần A kết hợp sai số, kiểm định thống kê và baseline naive; phần B đánh giá phân loại trên tập kiểm thử. Tập huấn luyện và kiểm thử chuỗi thời gian được chia theo thứ tự thời gian để hạn chế rò rỉ dữ liệu.

## CHƯƠNG 2. PHẦN A – CHUỖI THỜI GIAN (AAPL)

### 2.1. Khảo sát ban đầu

Chuỗi giá đóng cửa đã điều chỉnh gồm **1.258 phiên** (02/01/2020 – 31/12/2024), không có giá trị thiếu. Giá tăng từ 72,22 lên 248,43 USD (+244%), với hai đoạn giảm rõ: đáy 54,08 USD ngày 23/03/2020 (COVID) và mức giảm ~30% trong năm 2022. Không thấy mẫu mùa vụ theo năm. Biến động tính bằng USD tăng theo mức giá (độ lệch chuẩn thay đổi giá/ngày 2,11–3,34 USD), nên cần dùng log hoặc log-return.

![Hình 2.1 – Giá đóng cửa đã điều chỉnh của AAPL, 2020–2024](images/report/hinh_2_1.png)

*Hình 2.1 – Giá đóng cửa đã điều chỉnh của AAPL, 2020–2024*

**ACF/PACF** với số lag tối đa $L=\min\left(10\log_{10} n,\ n/5\right)=30$: ACF đạt 0,994 ở lag 1 và vẫn 0,847 ở lag 30; PACF chỉ có một gai ở lag 1 (0,995), từ lag 2 gần 0 (−0,009). Đây là dạng điển hình của random walk.

![Hình 2.2 – ACF và PACF của giá đóng cửa (30 lag)](images/report/hinh_2_2.png)

*Hình 2.2 – ACF và PACF của giá đóng cửa (30 lag)*

**Thống kê trượt (cửa sổ 7, 30, 90 phiên):** rolling mean đi theo xu hướng giá; rolling std 30 phiên dao động 4,53–6,54 USD tùy năm, đỉnh 12,66 USD ngày 16/07/2024. Tính theo % giá thì 2020 biến động mạnh nhất (5,43%), 2024 thấp nhất (3,00%). Chuỗi **không dừng** cả về trung bình lẫn phương sai.

![Hình 2.3 – Rolling mean và rolling std với cửa sổ 7, 30, 90 phiên](images/report/hinh_2_3.png)

*Hình 2.3 – Rolling mean và rolling std với cửa sổ 7, 30, 90 phiên*

### 2.2. Xử lý khoảng trống và nội suy

Xóa ngẫu nhiên 5% số phiên theo cơ chế MCAR (62 phiên, seed 42), điền lại bằng năm cách và so với giá thật tại đúng các điểm đã xóa. Ljung-Box (lag 10) kiểm tra tự tương quan của phần dư.

*Bảng 2.1 – So sánh phương pháp nội suy (62 điểm bị xóa)*

| Phương pháp | MAE (USD) | RMSE (USD) | Ljung-Box p |
|-----------------|---------------|----------------|-----------------|
| Tuyến tính      | 1,3650        | 1,7157         | 0,4162          |
| Cubic spline    | 1,5085        | 1,8227         | 0,9124          |
| Đa thức bậc 3   | 1,5228        | 1,8587         | 0,8472          |
| Đa thức bậc 2   | 1,5363        | 2,0125         | 0,9392          |
| Forward fill    | 1,9666        | 2,5442         | 0,3119          |

- Nội suy tuyến tính tốt nhất, giảm MAE 30,6% và RMSE 32,6% so với forward fill: với chuỗi gần random walk, đường thẳng nối hai điểm lân cận là ước lượng hợp lý nhất. Ljung-Box cho p > 0,05 ở cả năm phương pháp.

- interpolate(method="spline") của pandas là spline làm trơn (không đi qua điểm đã biết), nên dùng CubicSpline của scipy.

- Hạn chế: 62 điểm cách nhau không đều nên lag của Ljung-Box không tương ứng độ trễ thời gian; nội suy hai phía dùng thông tin tương lai. Dữ liệu gốc không thiếu nên các bước sau dùng chuỗi gốc.

### 2.3. Kiểm định tính dừng

ADF và Phillips–Perron (PP) có H₀ "có nghiệm đơn vị" (dừng khi p < 0,05); KPSS có H₀ "chuỗi dừng" (dừng khi p > 0,05). Chuỗi được kết luận dừng khi cả ba đồng thuận. PP được **tự cài đặt** (OLS + phương sai dài hạn Newey–West + bảng MacKinnon) vì arch không thuộc danh sách thư viện cho phép; trên giá gốc cho p = 0,8628, khớp với arch (0,8629).

*Bảng 2.2 – Kiểm định tính dừng trước và sau biến đổi*

| Chuỗi           | ADF p | KPSS p | PP p | Dừng? |
|---------------------|-----------|------------|----------|-----------|
| Giá gốc             | 0,8446    | ≤ 0,01     | 0,8628   | Không     |
| Sai phân bậc 1      | < 0,001  | ≥ 0,10     | < 0,001 | Có        |
| Sai phân bậc 2      | < 0,001  | ≥ 0,10     | < 0,001 | Có (thừa) |
| Log                 | 0,5521    | ≤ 0,01     | 0,5156   | Không     |
| Box-Cox (λ = 1,007) | 0,8462    | ≤ 0,01     | 0,8644   | Không     |
| Log-return          | < 0,001  | ≥ 0,10     | < 0,001 | Có        |

Log và Box-Cox chỉ ổn định phương sai, không khử xu hướng; sai phân bậc 1 và log-return dừng nên **d = 1**. Chọn **log-return** $r_t=\ln\left(P_t/P_{t-1}\right)$ vì vừa dừng, vừa có đơn vị % để so sánh giữa các mức giá, và khôi phục được giá dự báo $\hat{P}_t=P_{t-1}\ e^{\hat{r}_t}$.

### 2.4. Phân rã chuỗi thời gian

Áp dụng Additive, Multiplicative và STL với chu kỳ 252 phiên (một năm giao dịch); chất lượng đo bằng tỷ lệ $\mathrm{Var}(R)/\mathrm{Var}(y)$.

$$y_t=T_t+S_t+R_t\ \ (\text{Additive, STL}),\qquad y_t=T_t\times S_t\times R_t\ \ (\text{Multiplicative})$$

*Bảng 2.3 – Tỷ lệ phương sai phần dư (period = 252)*

| Mô hình    | $\mathrm{Var}(R)/\mathrm{Var}(y)$ | Ghi chú            |
|----------------|-----------------|------------------------|
| STL            | 3,77%           | Giữ đủ 1.258 điểm      |
| Additive       | 5,73%           | Mất 252 điểm ở hai đầu |
| Multiplicative | 5,80%           | Xấp xỉ Additive        |

STL có phần dư nhỏ nhất nhưng tạo **mùa vụ ảo**: thành phần mùa vụ nhảy 18,82 USD trong ngày 02/01/2024 (trung vị 0,94 USD/ngày) và phần dư có ACF lag 1 = 0,970, không phải nhiễu trắng. Phần dư nhỏ không đồng nghĩa phân rã tốt. Chuỗi đã loại mùa vụ ($y_t-S_t$) và loại xu hướng ($y_t-T_t$) được giữ lại; các bước sau dùng STL trên **log giá với period = 5**, khi đó ACF lag 1 của phần dư giảm còn 0,166.

![Hình 2.4 – Phân rã STL của giá đóng cửa (period = 252)](images/report/hinh_2_4.png)

*Hình 2.4 – Phân rã STL của giá đóng cửa (period = 252)*

### 2.5. Trích xuất đặc trưng thời gian

*Bảng 2.4 – Đặc trưng thời gian (27 cột)*

| Nhóm                | Số cột | Cách tạo                                              |
|-------------------------|------------|-----------------------------------------------------------|
| Chu kỳ sin/cos          | 4          | Ngày trong tuần (T = 5), tháng (T = 12)                   |
| Ngày lễ (holidays.NYSE) | 3          | is_holiday, trước lễ (46), sau lễ (47)                    |
| Sự kiện                 | 5          | COVID crash, iPhone, WWDC, earnings và phiên sau earnings |
| Thống kê trượt          | 15         | mean, std, min, max, skew × cửa sổ 5, 21, 63; shift(1)    |

Bảng đặc trưng còn 1.195 dòng × 28 cột sau khi bỏ các dòng thiếu do cửa sổ trượt. Chọn T = 5 vì sàn chỉ giao dịch thứ 2 – thứ 6, khi đó thứ 6 nằm kề thứ 2. is_holiday luôn bằng 0 (sàn đóng cửa) nên bị loại khi dự báo. roll_std_5 đạt 7,3% giá ngày 17/03/2020, gấp ~5 lần trung vị, thể hiện volatility clustering. shift(1) bảo đảm đặc trưng ngày t chỉ dùng dữ liệu đến t − 1.

### 2.6. Phát hiện dị thường

*Bảng 2.5 – Kết quả ba phương pháp phát hiện dị thường*

| Phương pháp    | Đầu vào / tham số                    | Số dị thường | Trùng COVID (34 phiên) |
|--------------------|------------------------------------------|------------------|----------------------------|
| Rolling Z-score    | Chuỗi đã loại mùa vụ; w = 21, \|z\| > 3 | 27               | 0                          |
| Isolation Forest   | Cửa sổ 10 log-return; contamination 0,02 | 25               | 23                         |
| STL residual + MAD | Log giá, period 5; robust z > 3,5       | 16               | 9                          |

$$J(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad z_t^{\text{robust}}=\frac{x_t-\mathrm{med}(x)}{1{,}4826\cdot\mathrm{MAD}(x)}$$

Jaccard giữa các cặp: Z-score – IF = 0, Z-score – STL = 0, **IF – STL = 0,171** (6 ngày chung, đều trong 3/2020). Không ngày nào được cả ba phương pháp cùng báo. Z-score bắt cú sốc một ngày nhưng bỏ sót COVID vì std trượt tăng theo biến động; Isolation Forest bắt giai đoạn bất thường nhưng "lan" sang các ngày lân cận; STL + MAD bắt được cả hai (nếu dùng σ thay MAD chỉ còn 8 dị thường) nhưng dùng dữ liệu tương lai.

*Bảng 2.6 – Đối chiếu dị thường với sự kiện*

| Thời điểm         | Phương pháp | Nguyên nhân có thể                              |
|-----------------------|-----------------|-----------------------------------------------------|
| 3/2020                | IF, STL         | Đại dịch COVID-19, ngắt giao dịch toàn thị trường   |
| 31/07/2020 (+10,5%)   | Z-score         | Kết quả quý vượt kỳ vọng, chia tách cổ phiếu 4:1    |
| 9/2020                | IF, STL         | Bán tháo cổ phiếu công nghệ (AAPL −6,7% ngày 08/09) |
| 6/2022                | Z-score         | CPI tăng 8,6%, kỳ vọng Fed tăng lãi suất            |
| 03/05/2024 (+6%)      | Z-score         | Kết quả quý, mua lại cổ phiếu 110 tỷ USD            |
| 10–11/06/2024 (+7,3%) | STL, Z-score    | WWDC 2024 công bố Apple Intelligence                |

**Dị thường giả:** ngày 02/01/2024 có z = 9,20 trong khi giá thật giảm 3,58%, do mùa vụ ảo của STL (period 252) nhảy −18,82 USD; tương tự ngày 31/12/2020 và 03/09/2021. Chất lượng phát hiện dị thường phụ thuộc chất lượng phân rã, nên các điểm phát hiện cần đối chiếu bối cảnh thay vì tự động loại bỏ.

![Hình 2.5 – Dị thường của ba phương pháp trên time plot (vùng cam: COVID crash)](images/report/hinh_2_5.png)

*Hình 2.5 – Dị thường của ba phương pháp trên time plot (vùng cam: COVID crash)*

### 2.7. Ma trận đặc trưng và dự báo bằng Random Forest

**Chọn lag:** PACF của log-return (n = 1.257, ngưỡng ±0,0553) có ý nghĩa ở lag 1 (−0,112), 7 (0,070), 8 (−0,095), 9 (0,101) và 18 (0,067). Chọn **p = 9** để bao trọn lag 1 và cụm 7–9; bỏ lag 18 vì với 30 lag, kỳ vọng ~1,5 lag vượt ngưỡng do ngẫu nhiên.

*Bảng 2.7 – Ma trận đặc trưng dự báo*

| Nhóm           | Số cột | Cách tạo (chỉ dùng dữ liệu đến t − 1)                    |
|--------------------|------------|--------------------------------------------------------------|
| Lag                | 9          | $r_{t-1},\ \dots,\ r_{t-9}$                             |
| Rolling log-return | 15         | mean, std, min, max, skew × 5, 21, 63; shift(1)              |
| Thời gian          | 6          | sin/cos thứ và tháng, trước/sau ngày lễ                      |
| STL nhân quả       | 3          | seasonal, resid, độ dốc trend; STL chạy lại chỉ trên quá khứ |
| Tổng               | 33         |                                                              |

Ma trận có 1.194 dòng (03/04/2020 – 31/12/2024), chia theo thời gian: **train 942 dòng** (đến 29/12/2023), **test 252 dòng** (năm 2024). Mô hình RandomForestRegressor (300 cây, min_samples_leaf = 5) dự báo log-return rồi đổi về giá; baseline naive $\hat{P}_t=P_{t-1}$.

*Bảng 2.8 – Ablation trên tập test 2024*

| Mô hình | Mục tiêu / đặc trưng   | MAE (USD) | RMSE (USD) | So với naive |
|-------------|----------------------------|---------------|----------------|------------------|
| Naive       | –                          | 2,1199        | 2,8823         | –                |
| A. Chỉ lag  | Log-return / 9 lag         | 2,1105        | 2,8818         | −0,44%           |
| B. Đầy đủ   | Log-return / 33            | 2,1715        | 2,9187         | +2,43%           |
| C. Đầy đủ   | Giá thô / 33 + giá hôm qua | 20,2895       | 27,2800        | +857%            |

- **Biến đổi chuỗi dừng là bước quan trọng nhất:** C có MAE gấp 9,3 lần B, vì Random Forest không ngoại suy được (giá train tối đa 195,58 USD, dự báo C tối đa 192,16 USD trong khi giá 2024 lên ~257 USD).

- Chỉ mô hình A vượt naive và mức cải thiện rất nhỏ; thêm đặc trưng (B) làm kém đi. Feature importance trung bình mỗi cột: lag 0,045, STL 0,042, rolling 0,029, thời gian 0,007.

- R² train 0,622 nhưng R² test −0,034; tỷ lệ đoán đúng hướng 48,4% (122/252, p nhị thức = 0,66), không hơn tung đồng xu. Kết quả phù hợp giả thuyết thị trường hiệu quả dạng yếu.

- Hạn chế: PACF chọn p được tính trên toàn chuỗi (gồm cả năm test); chỉ có một lần chia train/test, cần bổ sung walk-forward.

### 2.8. Nhân quả Granger (nâng cao)

Sáu biến (AAPL, NVDA, S&P 500, VIX, TNX, khối lượng AAPL) được đưa về chuỗi dừng (log-return cho giá và khối lượng, sai phân bậc 1 cho VIX và TNX); sau biến đổi cả 6 đều dừng theo ba kiểm định. VAR chọn bậc AIC = 7, BIC = 0, HQIC = 2; dùng p = 2 làm chính và p = 7 kiểm tra độ vững. Kiểm định F cho 30 cặp có hướng, hiệu chỉnh FDR (Benjamini–Hochberg) và Bonferroni.

*Bảng 2.9 – Ma trận p-value Granger (p = 2, chưa hiệu chỉnh; dòng = nguyên nhân)*

| X \\ Y | AAPL | NVDA | SP500 | VIX | TNX | Vol |
|------------|----------|----------|-----------|---------|---------|---------|
| AAPL       | –        | 0,008    | 0,065     | 0,000   | 0,013   | 0,083   |
| NVDA       | 0,074    | –        | 0,010     | 0,413   | 0,040   | 0,054   |
| SP500      | 0,000    | 0,000    | –         | 0,021   | 0,010   | 0,009   |
| VIX        | 0,001    | 0,001    | 0,004     | –       | 0,003   | 0,002   |
| TNX        | 0,228    | 0,072    | 0,157     | 0,889   | –       | 0,718   |
| AAPL_Vol   | 0,762    | 0,357    | 0,313     | 0,188   | 0,857   | –       |

Số quan hệ có ý nghĩa ở p = 2 / p = 7: chưa hiệu chỉnh 15 / 14, FDR 14 / 13, Bonferroni 6 / 6. **13 quan hệ** vững qua FDR ở cả hai độ trễ; **4 quan hệ lõi** (Bonferroni ở cả hai): SP500 → AAPL, SP500 → NVDA, VIX → AAPL, VIX → AAPL_Vol.

- SP500 và VIX dẫn dắt (bậc ra 5), AAPL trung gian (bậc ra 3), NVDA, TNX và khối lượng chỉ tiếp nhận. SP500 → AAPL có ý nghĩa nhưng chiều ngược lại thì không (p = 0,065): thông tin lan từ thị trường xuống cổ phiếu.

- Granger là quan hệ dự báo, không phải nhân quả thật; kiểm định từng cặp không kiểm soát biến thứ ba và không bắt tác động trong cùng ngày. Quan hệ có ý nghĩa thống kê nhưng nhỏ, nhất quán với việc Random Forest không vượt naive đáng kể.

![Hình 2.6 – Đồ thị nhân quả có hướng (đỏ: lõi Bonferroni)](images/report/hinh_2_6.png)

*Hình 2.6 – Đồ thị nhân quả có hướng (đỏ: lõi Bonferroni)*

### 2.9. Tổng kết Phần A

*Bảng 2.10 – Tổng hợp Phần A*

| Bước  | Phát hiện chính                             | Quyết định            |
|-----------|-------------------------------------------------|---------------------------|
| Khảo sát  | ACF giảm chậm, PACF chỉ lag 1, rolling thay đổi | Chuỗi không dừng          |
| Nội suy   | Tuyến tính tốt nhất (MAE 1,365 USD)             | Nội suy tuyến tính        |
| Tính dừng | Giá I(1); log, Box-Cox không đủ                 | Log-return                |
| Phân rã   | STL 3,77% nhưng mùa vụ ảo khi period 252        | STL log giá, period 5     |
| Dị thường | Ba phương pháp bổ sung nhau (Jaccard ≤ 0,171)   | Không tự động xóa         |
| Dự báo    | A −0,44% so với naive; C gấp 9,3 lần B          | Lag p = 9 trên log-return |
| Granger   | 13 quan hệ vững, 4 lõi từ SP500 và VIX          | Tham khảo biến ngoại sinh |

Tiền xử lý quyết định mô hình có dùng được hay không: cùng Random Forest, chỉ khác bước biến đổi chuỗi dừng, MAE chênh nhau 9,3 lần. Mọi lựa chọn cần được kiểm chứng, vì phân rã có phần dư nhỏ vẫn có thể sinh dị thường giả. Log-return ngày gần như ngẫu nhiên nên lợi thế dự báo so với naive rất nhỏ; các kết luận giới hạn trong dữ liệu AAPL 2020–2024.

## CHƯƠNG 3. PHẦN B – TIỀN XỬ LÝ VĂN BẢN (IMDB)

### 3.1. Dữ liệu và chia tập

Bộ IMDB Large Movie Review (Maas và cộng sự, 2011; Hugging Face stanfordnlp/imdb) gồm 50.000 review tiếng Anh, nhãn cân bằng (25.000 tích cực / 25.000 tiêu cực), không có giá trị thiếu. Hai tập gốc được gộp lại để xóa trùng trước khi chia: có **418 review trùng**, không trường hợp nào trùng nội dung mà khác nhãn. Tỷ lệ trùng phụ thuộc lớp (tiêu cực 1,21%, tích cực 0,46%; χ² = 82,57, p = 1,0·10⁻¹⁹).

Sau khi xóa trùng còn 49.582 mẫu, chia phân tầng 50/50 (seed 42): **train 24.791 / test 24.791**, không có review nào nằm ở cả hai tập. Mọi bước học (từ vựng, IDF, Word2Vec, BPE) chỉ dùng train. Hạn chế: chia theo review chứ không theo phim, nên tên phim có thể xuất hiện ở cả hai tập.

### 3.2. Khám phá dữ liệu văn bản (EDA)

EDA thực hiện trên văn bản thô của tập train.

#### 3.2.1. Phân phối độ dài

*Bảng 3.1 – Độ dài review theo lớp*

| Chỉ số | Trung bình (neg / pos) | Trung vị (neg / pos) | Mann–Whitney p | Effect size r | KS D (p)   |
|------------|----------------------------|--------------------------|--------------------|-------------------|----------------|
| Số từ      | 228,3 / 232,5              | 174 / 171                | 0,0868             | −0,013            | 0,023 (0,0025) |
| Số ký tự   | 1.287 / 1.322              | 971 / 963                | 0,2715             | −0,008            | 0,022 (0,0056) |

Phân phối lệch phải mạnh (skewness 2,1–2,4). Mann–Whitney không bác bỏ H₀ và effect size gần 0; KS phát hiện khác biệt hình dạng nhưng D chỉ ~0,02. Kết luận: **độ dài không phân biệt được cảm xúc**, mô hình phải dựa vào từ vựng.

![Hình 3.1 – Phân phối số từ theo lớp: histogram, boxplot, ECDF (thang log)](images/report/hinh_3_1.png)

*Hình 3.1 – Phân phối số từ theo lớp: histogram, boxplot, ECDF (thang log)*

#### 3.2.2. Tần suất từ, word cloud và TTR

Tách từ tối thiểu (chữ thường, regex \[a-z'\]+) cho ~2,9 triệu token mỗi lớp và 87.639 từ khác nhau. Bảng top-50 của hai lớp trùng **45/50 từ**, gần như toàn từ chức năng; token rác **br** (từ thẻ <br />) chiếm ~1,7–1,8% tổng token. Chỉ có ở top-50 tích cực: good, very, more, has, when; chỉ có ở tiêu cực: bad, just, even, no, there (bảng đầy đủ ở notebook 06, mục 1.3b). Word cloud của hai lớp gần như giống nhau vì bị từ chức năng chi phối.

![Hình 3.2 – Word cloud theo lớp (dữ liệu thô, tự cài bằng matplotlib)](images/report/hinh_3_2.png)

*Hình 3.2 – Word cloud theo lớp (dữ liệu thô, tự cài bằng matplotlib)*

Log-ratio có làm trơn Laplace cho thấy từ đặc trưng lớp tiêu cực là từ cảm xúc (waste, worst, atrocious, laughable, unwatchable), còn lớp tích cực chủ yếu là **tên riêng** (ponyo, miyazaki, matthau…). Mô hình có nguy cơ học bộ phim thay vì cảm xúc.

$$\mathrm{TTR}=\frac{V}{N}$$

với V là số từ khác nhau, N là tổng số token.

TTR phụ thuộc mạnh vào độ dài (Spearman = −0,812): TTR trung bình theo review còn cho kết quả đảo chiều (neg 0,651 > pos 0,645). Khi so trên **cùng 1 triệu token** (10 seed), lớp tích cực có TTR 0,0409 so với 0,0386 (cao hơn ~5,9%, ổn định 10/10 lần).

#### 3.2.3. Định luật Zipf

$$f(r)=\frac{C}{r^{s}}\quad\Longleftrightarrow\quad\log f(r)=\log C-s\log r$$

Hồi quy log-log trên toàn bộ hạng cho s = 1,572 (R² = 0,978), nhưng R² cao gây hiểu lầm vì đuôi hàng chục nghìn từ hiếm chi phối phép fit. Trên hạng 10–10.000, s = **1,222**: tuân theo luật lũy thừa nhưng dốc hơn Zipf lý tưởng (s = 1). **41,1%** từ vựng là hapax (36.016 từ chỉ xuất hiện một lần). Hệ quả: đầu phân phối gợi ý xử lý stop-word, đuôi dài cần min_df khi vector hóa.

![Hình 3.3 – Phân phối tần suất từ trên thang log-log](images/report/hinh_3_3.png)

*Hình 3.3 – Phân phối tần suất từ trên thang log-log*

### 3.3. Chuẩn hóa văn bản

Pipeline 6 bước, thay nhiễu bằng khoảng trắng để tránh dính từ. Ở bước 5, dấu ' chỉ giữ khi nằm giữa hai chữ (giữ don't) và chỉ xóa số đứng riêng (giữ 80s, 3d).

*Bảng 3.2 – Từ vựng sau từng bước chuẩn hóa (train)*

| Bước                              | Từ vựng | Δ so với bước trước | Review bị đổi |
|---------------------------------------|-------------|-------------------------|-------------------|
| 0\. Thô                               | 282.145     | –                       | –                 |
| 1\. Chữ thường                        | 252.993     | −10,33%                 | 99,6%             |
| 2\. Xóa HTML                          | 237.385     | −6,17%                  | 58,5%             |
| 3\. Xóa URL                           | 237.298     | −0,04%                  | 0,4%              |
| 4\. Xóa mention/hashtag               | 237.238     | −0,03%                  | 0,5%              |
| 5\. Ký tự đặc biệt, số (có điều kiện) | 82.209      | −65,35%                 | ≈ 100%            |
| 6\. Chuẩn hóa khoảng trắng            | 82.209      | 0%                      | ≈ 100%            |

Từ vựng giảm **70,9%**, không review nào bị rỗng. Độ dài trung bình gần như không đổi (230,4 → 228,9 token); Wilcoxon cho p < 10⁻³⁰⁰ nhưng trung vị chỉ giảm 1 token/review, nên hiệu quả chính là **giảm biến thể nhiễu** chứ không rút ngắn văn bản. Hạn chế: xóa số đứng riêng làm mất điểm dạng 7/10, regex hashtag xóa cả \#1.

### 3.4. So sánh chiến lược tokenization

*Bảng 3.3 – So sánh 4 cách tách (OOV đo trên tập test)*

| Tokenizer        | Từ vựng | OOV token | OOV type | Độ dài TB |
|----------------------|-------------|---------------|--------------|---------------|
| Word (NLTK)          | 75.626      | 0,61%         | 33,08%       | 235,3         |
| Sentence (NLTK)      | 293.462     | 97,10%        | 99,08%       | 12,2          |
| Character            | 38          | 0%            | 0%           | 1.255,4       |
| BPE 30k (tokenizers) | 30.000      | 0%            | –            | 246,3         |

- Word-level: OOV theo token thấp nhưng theo type cao (33%), vì từ lạ chủ yếu là từ hiếm (đúng phân phối Zipf). Treebank tách didn't → did + n't, giữ được một token phủ định dùng chung.

- Sentence-level không dùng làm từ vựng được (97% câu test chưa gặp). Character không có OOV nhưng chuỗi dài gấp 5,3 lần word-level (38 ký hiệu = 26 chữ + 10 số + ' + khoảng trắng).

- BPE cân bằng tốt nhất (OOV 0%, dài hơn word-level 4,7%); tăng từ vựng BPE 500 → 60k làm độ dài giảm 438 → 242. Tuy nhiên BPE tách didn't thành didn + ' + t (phân tán phủ định) và vẫn sinh \[UNK\] với ký tự chưa gặp (superb. → superb + \[UNK\]).

**Chọn word-level (NLTK)** cho các bước sau vì stop-word, stemming và MI đều cần từ nguyên vẹn.

### 3.5. Loại bỏ stop-word

So sánh ba phiên bản với Multinomial Naive Bayes: A giữ nguyên, B bỏ 198 stop-word NLTK, C bỏ nhưng giữ 21 từ phủ định. MI được tính giữa sự có mặt của từ và nhãn.

*Bảng 3.4 – Ảnh hưởng của stop-word*

| Phiên bản       | Từ vựng | Giảm token | MI TB top-1000 (bit) | NB accuracy | NB F1 macro |
|---------------------|-------------|----------------|--------------------------|-----------------|-----------------|
| A. Giữ nguyên       | 75.626      | 0%             | 0,0026                   | 83,73%          | 83,72%          |
| B. Bỏ stop-word     | 75.476      | −47,48%        | 0,0024                   | 85,37%          | 85,37%          |
| C. Bỏ, giữ phủ định | 75.479      | −46,72%        | 0,0024                   | 85,32%          | 85,31%          |

- Bỏ stop-word giảm gần nửa số token nhưng từ vựng gần như không đổi. NB tăng 1,64 điểm, có ý nghĩa (McNemar 300 vs 706 review, p = 2,4·10⁻³⁷); giữ phủ định không khác biệt với B (p = 0,347).

- Tuy nhiên MI trung bình giảm ~8%: stop-word mang thông tin (MI TB 0,00152 so với 0,00009 của từ thường; no hạng 12, n't hạng 18; 63 stop-word trong top-1000 MI). Câu "this movie is not good at all" có P(pos) = 0,337 ở bản A nhưng 0,415 ở bản B vì mất not.

- NB tốt hơn vì mô hình cộng log-xác suất cho mỗi lần từ xuất hiện; stop-word lặp nhiều làm các tín hiệu nhỏ cộng dồn lấn át từ nội dung. Token n't không nằm trong danh sách NLTK nên phủ định rút gọn vẫn còn ở bản B, giải thích vì sao C ≈ B.

**Bỏ stop-word không phải lúc nào cũng tốt**: kết quả phụ thuộc mô hình và tokenizer. Chọn bản B cho các bước sau.

### 3.6. Stemming và lemmatization

Áp dụng trên bản B (từ vựng gốc 75.476). Collision rate là tỷ lệ từ bị gộp chung dạng gốc với ít nhất một từ khác. Đánh giá bằng Logistic Regression, Stratified 5-fold CV trên train (vectorizer nằm trong Pipeline), so với baseline bằng t-test cặp.

$$\mathrm{CR}=\frac{\left|\left\lbrace w\in V:\ \exists\ w'\neq w,\ \mathrm{stem}(w')=\mathrm{stem}(w)\right\rbrace \right|}{|V|}$$

*Bảng 3.5 – Stemming và lemmatization*

| Phương pháp | Từ vựng sau | Giảm từ vựng | Collision rate | LR CV accuracy | p (t-test cặp) |
|-----------------|-----------------|------------------|--------------------|--------------------|--------------------|
| Không chuẩn hóa | 75.476          | 0%               | –                  | 87,29%             | –                  |
| Porter          | 52.006          | 31,10%           | 47,16%             | 86,68%             | 0,003              |
| Snowball        | 51.354          | 31,96%           | 48,09%             | 86,69%             | 0,056              |
| WordNet (noun)  | 67.881          | 10,06%           | 20,02%             | 87,12%             | 0,268              |
| WordNet + POS   | 65.386          | 13,37%           | 33,19%             | 86,98%             | 0,164              |

Không phương pháp nào cải thiện accuracy; gộp càng mạnh thì càng giảm (Porter giảm 0,61 điểm, có ý nghĩa). Stemming gây over-stemming (Porter gộp 24 từ vào gener; organ và organic chung gốc), lemmatization cũng gộp sai (scared → scar). Với ~25 nghìn review và LR có regularization, giảm từ vựng không làm tăng chất lượng. **Không dùng chuẩn hóa hình thái.** Lưu ý: các fold chồng lấn nên t-test cặp hơi lạc quan.

### 3.7. Vector hóa và phân tích không gian đặc trưng

BoW và TF-IDF (n-gram 1, 1–2, 1–3; min_df = 2) học trên train. Word2Vec skip-gram + negative sampling tự cài bằng PyTorch (100 chiều, cửa sổ 5, 3 epoch, từ vựng 28.774 từ), vector review là trung bình vector từ. Cosine, t-SNE và silhouette tính trên mẫu 2.000 review test (1.000/lớp); silhouette dùng **nhãn thật** và khoảng cách cosine trong không gian gốc.

$$\text{tf-idf}(t,d)=\mathrm{tf}(t,d)\cdot\left[\ln\frac{1+N}{1+\mathrm{df}(t)}+1\right],\qquad \cos(\mathbf{a},\mathbf{b})=\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\ \lVert\mathbf{b}\rVert}$$

$$s(i)=\frac{b(i)-a(i)}{\max\lbrace a(i),\ b(i)\rbrace }$$

trong đó N là số review train, df(t) là số review chứa từ t; a(i) và b(i) là khoảng cách cosine trung bình từ review i tới các review cùng lớp và khác lớp.

*Bảng 3.6 – So sánh các biểu diễn vector*

| Biểu diễn   | Số chiều | Độ thưa | LR test acc. | Cosine gap/std | Silhouette |
|-----------------|--------------|-------------|------------------|--------------------|----------------|
| BoW 1-gram      | 44.432       | 99,78%      | 87,52%           | 0,071              | 0,006          |
| TF-IDF 1-gram   | 44.432       | 99,78%      | 88,83%           | 0,109              | 0,002          |
| TF-IDF 1–2-gram | 340.484      | 99,95%      | 88,97%           | 0,114              | 0,001          |
| TF-IDF 1–3-gram | 424.695      | 99,96%      | 88,88%           | 0,114              | 0,001          |
| Word2Vec (mean) | 100          | 0%          | 86,33%           | 0,174              | 0,068          |

- TF-IDF tốt hơn BoW 1,31 điểm; bigram thêm 0,14 điểm, trigram không cải thiện dù số chiều tăng. Lưu dạng thưa (CSR) chỉ tốn 29–50 MB thay vì 8,8–84 GB nếu lưu dày.

- Cosine cùng lớp chỉ cao hơn khác lớp rất ít (gap/std 0,07–0,17). Word2Vec có cosine tuyệt đối ~0,95 ở mọi cặp vì trung bình vector kéo mọi review về gần nhau; cos(good, bad) = 0,700 gần bằng cos(great, excellent) = 0,775 do từ trái nghĩa có ngữ cảnh giống nhau.

- **Nghịch lý:** Word2Vec có silhouette cao nhất nhưng LR kém nhất; TF-IDF gần như không tạo cụm nhưng LR tốt nhất. Khoảng cách tổng thể của TF-IDF bị chi phối bởi chủ đề, còn tín hiệu cảm xúc nằm ở vài chiều mà bộ phân loại tuyến tính học được. Tách được bằng siêu phẳng không đồng nghĩa với tụ thành cụm.

**Chọn TF-IDF 1–2-gram.**

![Hình 3.4 – t-SNE của các biểu diễn (mẫu 2.000 review test, tô màu theo nhãn)](images/report/hinh_3_4.png)

*Hình 3.4 – t-SNE của các biểu diễn (mẫu 2.000 review test, tô màu theo nhãn)*

### 3.8. Sentence Transformer (nâng cao)

all-MiniLM-L6-v2 tạo vector 384 chiều (chuẩn hóa L2), tối đa 256 token WordPiece; đầu vào giữ stop-word và dấu câu. Trên mẫu 2.000 review, **40,6%** vượt 256 token và bị cắt phần cuối. Embedding được lưu cache dạng .npy.

*Bảng 3.7 – TF-IDF và MiniLM: phân cụm và phân loại*

| Chỉ số                           | TF-IDF 1–2-gram | MiniLM |
|--------------------------------------|---------------------|------------|
| K-Means (k = 2): silhouette theo cụm | 0,0019              | 0,0577     |
| K-Means: ARI cụm – nhãn              | 0,0374              | 0,0194     |
| K-Means: độ khớp cụm – nhãn          | 59,67%              | 56,97%     |
| Linear SVM accuracy                  | 89,90%              | 81,76%     |
| Linear SVM F1 macro                  | 89,90%              | 81,76%     |

- MiniLM tạo cụm gọn hơn ~30 lần, nhưng cả hai đều không chia theo cảm xúc (độ khớp ~57–60%). Cụm thực chất chia theo **chủ đề/văn phong**: phim truyền hình (show, series, episode) và phim điện ảnh/kinh dị (movie, horror, acting).

- Khác biệt ngữ nghĩa: hai câu khen diễn đạt khác nhau có cosine TF-IDF 0,00 nhưng MiniLM 0,70. Với "not good at all" và "good", TF-IDF cho 1,00 (cả hai chỉ còn film, good) còn MiniLM 0,67, tức MiniLM nắm phủ định một phần.

- Linear SVM trên TF-IDF tốt hơn **8,14 điểm** (McNemar: 3.106 review chỉ TF-IDF đúng so với 1.088 chỉ MiniLM đúng, p = 5,9·10⁻²¹³). MiniLM tối ưu cho độ giống nghĩa chung, nén vào 384 chiều và bị cắt review dài. Chỉ 5,7% review bị cả hai đoán sai, nên kết hợp hai biểu diễn là hướng đáng thử.

![Hình 3.5 – Cosine giữa các câu thử: TF-IDF 1–2-gram và MiniLM](images/report/hinh_3_5.png)

*Hình 3.5 – Cosine giữa các câu thử: TF-IDF 1–2-gram và MiniLM*

### 3.9. Pipeline cuối và phân tích lỗi

Văn bản thô → chuẩn hóa 6 bước → tách từ NLTK → bỏ stop-word → TF-IDF 1–2-gram → Linear SVM: **accuracy và F1 macro trên test đều đạt 89,90%**. Đặc trưng có trọng số lớn nhất: tiêu cực worst, bad, boring, awful, waste; tích cực great, excellent, best, perfect, wonderful (cùng bigram one best).

Câu "This film is not good at all" chỉ còn \[film, good\] và bị đoán tích cực (điểm SVM +0,50); câu "expected terrible … surprisingly good" đúng nhưng sát ranh giới (+0,04). Đây là ví dụ minh họa, không phải tỷ lệ lỗi trên toàn tập test. Hạn chế: việc chọn cấu hình ở các mục 3.5 và 3.7 dựa trên tập test, nên kết quả cuối có thể hơi lạc quan; cần một tập validation riêng.

### 3.10. Tổng kết Phần B

*Bảng 3.8 – Tổng hợp Phần B*

| Kỹ thuật         | Kết quả chính                        | Quyết định      |
|----------------------|------------------------------------------|---------------------|
| Chuẩn hóa            | Từ vựng −70,9%, độ dài gần như không đổi | Giữ                 |
| Tokenization         | Word OOV 0,61% (token); BPE OOV 0%       | Word (NLTK)         |
| Stop-word            | NB 83,73% → 85,37% nhưng mất phủ định    | Bỏ stop-word        |
| Stemming / lemma     | Từ vựng −10–32%, LR giảm 0,2–0,6 điểm    | Không dùng          |
| Vector hóa           | TF-IDF 1–2-gram LR 88,97%                | TF-IDF 1–2-gram     |
| Sentence Transformer | SVM 81,76% so với 89,90%                 | TF-IDF + Linear SVM |

Không có bước tiền xử lý luôn tốt: mỗi bước cần kiểm chứng bằng thực nghiệm. Ý nghĩa thống kê khác ý nghĩa thực tế (với ~25 nghìn mẫu, khác biệt rất nhỏ vẫn có p cực nhỏ). Chỉ số trung gian như MI, silhouette không thay thế được đánh giá phân loại cuối. Accuracy ở các mục dùng mô hình và cách đánh giá khác nhau (NB, LR 5-fold, LR/SVM trên test) nên chỉ so sánh trong cùng một mục.

## CHƯƠNG 4. SO SÁNH VÀ THẢO LUẬN

Kết quả chi tiết của từng kỹ thuật đã được tổng hợp ở mục 2.9 và 3.10. Chương này thảo luận các vấn đề xuyên suốt cả hai phần.

### 4.1. Tiền xử lý quyết định hiệu quả của mô hình

*Bảng 4.1 – Ảnh hưởng của các bước tiền xử lý chính*

| Bước tiền xử lý               | Chỉ số              | Không áp dụng | Có áp dụng | Kết luận     |
|-----------------------------------|-------------------------|-------------------|----------------|------------------|
| Biến đổi về log-return (A)        | MAE Random Forest (USD) | 20,29             | 2,17           | Giảm 89,3%       |
| Nội suy tuyến tính thay ffill (A) | MAE nội suy (USD)       | 1,97              | 1,37           | Giảm 30,6%       |
| Chọn lag theo PACF (A)            | MAE so với naive        | +2,43% (33 cột)   | −0,44% (9 lag) | Gọn hơn, tốt hơn |
| Chuẩn hóa văn bản (B)             | Kích thước từ vựng      | 282.145           | 82.209         | Giảm 70,9%       |
| Bỏ stop-word (B)                  | Accuracy Naive Bayes    | 83,73%            | 85,37%         | Tăng 1,64 điểm   |
| Stemming Porter (B)               | Accuracy LR 5-fold      | 87,29%            | 86,68%         | Giảm 0,61 điểm   |
| TF-IDF thay BoW (B)               | Accuracy LR             | 87,52%            | 88,83%         | Tăng 1,31 điểm   |

Ở cả hai phần, tiền xử lý đúng mang lại khác biệt lớn hơn so với việc chọn mô hình phức tạp. Cùng một Random Forest với cùng đặc trưng, chỉ khác biểu diễn mục tiêu, MAE chênh nhau 9,3 lần vì cây hồi quy không ngoại suy được khi giá vượt khoảng đã học. Ở Phần B, TF-IDF với Linear SVM vượt Sentence Transformer có sẵn tới 8,1 điểm.

Tuy nhiên, không bước nào tốt trong mọi trường hợp. Thêm đặc trưng làm dự báo kém đi; stemming giảm 32% từ vựng nhưng làm giảm accuracy; bỏ stop-word giúp Naive Bayes nhưng làm mất phủ định. Hiệu quả của một bước phụ thuộc vào dữ liệu, mô hình phía sau và các bước khác (ví dụ token n't do tokenizer tạo ra không nằm trong danh sách stop-word).

### 4.2. Ý nghĩa thống kê và ý nghĩa thực tế

Với cỡ mẫu lớn, khác biệt rất nhỏ vẫn cho p-value rất nhỏ, nên cần đọc p-value cùng với độ lớn của hiệu ứng:

- KS cho thấy độ dài review khác nhau giữa hai lớp (p = 0,0025) nhưng D chỉ 0,023; Mann–Whitney có effect size r = −0,013.

- Wilcoxon trên độ dài trước và sau chuẩn hóa có p < 10⁻³⁰⁰, nhưng trung vị chỉ giảm 1 token mỗi review.

- Granger tìm được 13 quan hệ vững sau hiệu chỉnh FDR, nhưng VAR theo BIC chọn 0 lag và Random Forest không vượt naive đáng kể: quan hệ có thật nhưng quá nhỏ để tạo lợi thế dự báo.

Ngược lại, khi không có ý nghĩa thống kê thì không nên diễn giải: tỷ lệ đoán đúng hướng 48,4% (p = 0,66) không khác tung đồng xu dù đường dự báo trông "bám sát" giá thật.

### 4.3. Chỉ số trung gian không thay thế đánh giá cuối

*Bảng 4.2 – Chỉ số trung gian so với kết quả cuối*

| Trường hợp           | Chỉ số trung gian              | Đánh giá cuối                                        |
|--------------------------|------------------------------------|----------------------------------------------------------|
| STL period 252 (A)       | Phần dư nhỏ nhất (3,77%)           | Mùa vụ ảo, sinh dị thường giả (z = 9,20 ngày 02/01/2024) |
| Random Forest đầy đủ (A) | R² train 0,622                     | R² test −0,034; kém naive 2,43%                          |
| Stop-word (B)            | MI cao (no, n't trong top-20)      | Bỏ đi lại làm Naive Bayes tốt hơn                        |
| Word2Vec, MiniLM (B)     | Silhouette cao nhất (0,068; 0,058) | Accuracy thấp hơn TF-IDF (86,33%; 81,76%)                |

Các chỉ số như phần dư phân rã, silhouette hay MI chỉ đo một khía cạnh của dữ liệu. Silhouette cao nghĩa là dữ liệu tụ thành cụm, nhưng cụm có thể theo chủ đề chứ không theo cảm xúc; một bộ phân loại tuyến tính vẫn có thể tách tốt dữ liệu không tạo cụm. Vì vậy mọi quyết định tiền xử lý trong đồ án đều được chốt bằng sai số dự báo hoặc accuracy trên dữ liệu chưa thấy, so với baseline.

### 4.4. Kiểm soát rò rỉ dữ liệu

Các biện pháp đã áp dụng: chia train/test theo thời gian (Phần A); đặc trưng rolling dùng shift(1); STL cho dự báo được chạy lại chỉ trên dữ liệu quá khứ; xóa review trùng trước khi chia (Phần B); từ vựng, IDF, Word2Vec và BPE chỉ học trên train; vectorizer đặt trong Pipeline khi chạy cross-validation.

Các rủi ro còn lại: PACF dùng để chọn số lag được tính trên toàn chuỗi; nội suy hai phía và STL hai chiều dùng thông tin tương lai (chỉ dùng cho phân tích hồi cứu); cấu hình stop-word và vector hóa được chọn trên tập test; chia IMDB theo review nên tên phim có thể xuất hiện ở cả train và test. Các rủi ro này có thể làm kết quả hơi lạc quan.

### 4.5. Hạn chế và khả năng tái lập

- **Phần A:** chỉ một cổ phiếu trong 2020–2024, một lần chia train/test; kiểm định Granger từng cặp không kiểm soát biến thứ ba; không có nhãn dị thường thật nên chỉ đánh giá gián tiếp qua sự kiện.

- **Phần B:** chỉ review phim tiếng Anh; MiniLM cắt 40,6% review dài; accuracy ở các mục dùng mô hình và cách đánh giá khác nhau nên chỉ so sánh trong cùng một mục.

- **Tái lập:** dữ liệu AAPL lưu cố định trên Hugging Face (không tải lại từ Yahoo Finance), IMDB lấy từ stanfordnlp/imdb, seed 42, phiên bản thư viện ghi trong requirements.txt, embedding MiniLM lưu cache theo đúng thứ tự mẫu; Jupyter Book được build tự động bằng GitHub Actions.

## CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kết luận

Đồ án đã thực hiện đầy đủ quy trình khảo sát, tiền xử lý và đánh giá định lượng trên hai loại dữ liệu, với các kết quả chính:

- **Chuỗi thời gian AAPL:** giá là chuỗi I(1), log-return dừng theo cả ba kiểm định; nội suy tuyến tính tốt nhất (MAE 1,37 USD); STL period 252 có phần dư nhỏ nhất nhưng tạo mùa vụ ảo; ba phương pháp dị thường bổ sung cho nhau (Jaccard ≤ 0,171). Random Forest với 9 lag chọn từ PACF chỉ hơn naive 0,44%, còn bỏ bước biến đổi chuỗi dừng làm MAE tăng 9,3 lần. Granger xác định SP500 và VIX là hai biến dẫn dắt, với 13 quan hệ vững và 4 quan hệ lõi.

- **Văn bản IMDB:** chuẩn hóa giảm 70,9% từ vựng; word-level NLTK được chọn (OOV 0,61%); bỏ stop-word tăng Naive Bayes 1,64 điểm; stemming và lemmatization không cải thiện; TF-IDF 1–2-gram là biểu diễn tốt nhất. Pipeline cuối đạt 89,90% accuracy, cao hơn MiniLM 8,1 điểm, nhưng vẫn sai với câu phủ định như "not good at all".

Bài học chung: tiền xử lý quyết định mô hình có dùng được hay không, nhưng mỗi bước phải được kiểm chứng bằng thực nghiệm, đánh giá bằng kết quả cuối so với baseline và đọc kiểm định thống kê cùng độ lớn hiệu ứng.

### 5.2. Hướng phát triển

- **Phần A:** đánh giá walk-forward trên nhiều cửa sổ thời gian; chọn số lag chỉ trên tập train; bổ sung SP500 và VIX làm biến ngoại sinh; so sánh với ARIMA và GARCH; dùng Granger có điều kiện trên VAR; thử Autoencoder 1D cho phát hiện dị thường.

- **Phần B:** tách tập validation riêng để chọn cấu hình; tạo n-gram trước khi bỏ stop-word hoặc đánh dấu phạm vi phủ định (not_good); giữ điểm đánh giá dạng 7/10; kết hợp TF-IDF với embedding MiniLM (chỉ 5,7% review bị cả hai đoán sai); tinh chỉnh Transformer trên IMDB; chia dữ liệu theo phim nếu có định danh.

## TÀI LIỆU THAM KHẢO

**Dữ liệu và mã nguồn**

1. Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/
2. Repository: https://github.com/KhoaTranFitus/DM_Preprocessing
3. Jupyter Book: https://khoatranfitus.github.io/DM_Preprocessing/
4. Dữ liệu AAPL: https://huggingface.co/datasets/khoatran1836/aapl-timeseries-2020-2024
5. Dữ liệu IMDB: https://huggingface.co/datasets/stanfordnlp/imdb
6. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning word vectors for sentiment analysis. *Proceedings of ACL 2011*, 142–150.

**Phương pháp**

7. Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics, 6*(1), 3–73.
8. Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association, 74*(366), 427–431.
9. Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica, 37*(3), 424–438.
10. Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics, 54*(1–3), 159–178.
11. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *Proceedings of the 8th IEEE International Conference on Data Mining*, 413–422.
12. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality. *Advances in Neural Information Processing Systems 26*, 3111–3119.
13. Phillips, P. C. B., & Perron, P. (1988). Testing for a unit root in time series regression. *Biometrika, 75*(2), 335–346.
14. Porter, M. F. (1980). An algorithm for suffix stripping. *Program, 14*(3), 130–137.
15. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992.
16. Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *Proceedings of ACL 2016*, 1715–1725.