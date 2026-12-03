# Đồ án Tiền xử lý dữ liệu — Data Preprocessing

Đồ án cá nhân thuộc môn Khai thác dữ liệu và ứng dụng (Data Mining and Applications), Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

## 1. Thông tin sinh viên

- **Họ và tên:** Trần Đình Khoa
- **MSSV:** [Điền MSSV]

## 2. Giới thiệu đồ án

Đồ án tập trung vào việc tìm hiểu, thực nghiệm và đánh giá các phương pháp tiền xử lý trên hai loại dữ liệu:

- **Phần A — Dữ liệu chuỗi thời gian (Time Series):** Dữ liệu giá cổ phiếu Apple (AAPL) và các biến tài chính liên quan trong giai đoạn 2020–2024.
- **Phần B — Dữ liệu văn bản (Text):** Dữ liệu đánh giá phim IMDB phục vụ bài toán phân loại cảm xúc.

Quá trình thực hiện, mã nguồn, kết quả thực nghiệm, biểu đồ và nhận xét được trình bày dưới dạng Jupyter Book.

## 3. Liên kết

- [GitHub Repository](https://github.com/KhoaTranFitus/DM_Preprocessing)
- [Jupyter Book — GitHub Pages](https://khoatranfitus.github.io/DM_Preprocessing/)
- [Đề bài đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)

## 4. Tập dữ liệu

### 4.1. Phần A — Dữ liệu chuỗi thời gian

- **Dataset:** AAPL Time Series 2020–2024.
- **Nguồn gốc:** Yahoo Finance.
- **Khoảng thời gian:** 01/01/2020–31/12/2024.
- **Tần suất:** Theo ngày giao dịch.
- **Định dạng:** CSV.
- **Nơi lưu trữ:** [Hugging Face Dataset](https://huggingface.co/datasets/khoatran1836/aapl-timeseries-2020-2024).

| Tệp dữ liệu | Mô tả |
|---|---|
| `apple_stock_5_years.csv` | Dữ liệu lịch sử giá cổ phiếu AAPL, khối lượng giao dịch, cổ tức và chia tách cổ phiếu. |
| `multivariate_5y.csv` | Dữ liệu đa biến gồm AAPL, NVDA, S&P 500, VIX, lợi suất trái phiếu chính phủ Mỹ kỳ hạn 10 năm và khối lượng giao dịch AAPL. |

Dữ liệu gốc được thu thập một lần từ Yahoo Finance bằng script `scripts/download_data.py` và lưu trữ trên Hugging Face nhằm đảm bảo khả năng tái lập kết quả thực nghiệm.

Notebook sử dụng dữ liệu CSV đã lưu trữ thay vì truy vấn trực tiếp Yahoo Finance trong mỗi lần thực thi.

### 4.2. Phần B — Dữ liệu văn bản

- **Dataset:** IMDB Large Movie Review Dataset.
- **Nguồn:** Stanford NLP (Maas et al., 2011).
- **Ngôn ngữ:** Tiếng Anh.
- **Bài toán:** Phân loại cảm xúc nhị phân.
- **Nơi lưu trữ:** [Hugging Face Dataset](https://huggingface.co/datasets/stanfordnlp/imdb).

Tập dữ liệu có 25.000 mẫu huấn luyện và 25.000 mẫu kiểm thử có nhãn, gồm hai lớp:

- `0`: Negative — đánh giá tiêu cực.
- `1`: Positive — đánh giá tích cực.

Dữ liệu được tải trực tiếp từ Hugging Face thông qua thư viện `datasets`, không yêu cầu tải dữ liệu thủ công.

Các tệp embedding MiniLM được lưu trong thư mục `data/embeddings/` để hỗ trợ quá trình thực nghiệm.

## 5. Nội dung thực hiện

### Phần A — Tiền xử lý dữ liệu chuỗi thời gian

- Khảo sát và phân tích dữ liệu.
- Xử lý giá trị thiếu và nội suy.
- Phân tích và xử lý giá trị ngoại lai.
- Biến đổi và phân tích đặc tính chuỗi thời gian.
- Trích xuất đặc trưng.
- Dự báo bằng Random Forest Regressor.
- Phân tích Granger causality.

### Phần B — Tiền xử lý dữ liệu văn bản

- Khảo sát và thống kê dữ liệu văn bản.
- Làm sạch và chuẩn hóa văn bản.
- Tokenization và xử lý từ.
- Biểu diễn văn bản dưới dạng vector.
- Phân tích và so sánh các phương pháp biểu diễn văn bản.
- Đánh giá hiệu quả của các phương pháp tiền xử lý đối với bài toán phân loại cảm xúc.

Chi tiết phương pháp, kết quả thực nghiệm và nhận xét được trình bày trong các notebook tương ứng.

## 6. Cấu trúc repository

```text
DM_Preprocessing/
├── .github/
│   └── workflows/
│       └── deploy.yml
├── book/
│   ├── index.md
│   ├── 03_temporal_preprocessing.ipynb
│   ├── 06_text_preprocessing.ipynb
│   ├── report.md
│   └── myst.yml
├── data/
│   ├── raw/
│   ├── processed/
│   └── embeddings/
│       ├── minilm_train.npy
│       └── minilm_test.npy
├── scripts/
│   └── download_data.py
├── .gitignore
├── requirements.txt
└── README.md
```

- `book/`: Nội dung báo cáo, notebook thực nghiệm và cấu hình Jupyter Book.
- `data/raw/`: Thư mục dành cho dữ liệu gốc.
- `data/processed/`: Thư mục dành cho dữ liệu sau tiền xử lý.
- `data/embeddings/`: Các tệp embedding MiniLM.
- `scripts/`: Script hỗ trợ thu thập dữ liệu gốc.
- `.github/workflows/`: Cấu hình tự động build và triển khai Jupyter Book.
- `requirements.txt`: Danh sách các thư viện Python cần thiết.

## 7. Hướng dẫn cài đặt và thực thi

### Bước 1. Clone repository

```bash
git clone https://github.com/KhoaTranFitus/DM_Preprocessing.git
cd DM_Preprocessing
```

### Bước 2. Tạo môi trường ảo

```bash
python -m venv .venv
```

Kích hoạt trên Windows:

```powershell
.venv\Scripts\activate
```

Kích hoạt trên Linux hoặc macOS:

```bash
source .venv/bin/activate
```

### Bước 3. Cài đặt các thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 4. Thực thi notebook

Mở các notebook trong thư mục `book/` bằng VS Code hoặc Jupyter Notebook, lựa chọn kernel của môi trường `.venv` và thực thi lần lượt:

1. `03_temporal_preprocessing.ipynb`
2. `06_text_preprocessing.ipynb`

Cần có kết nối Internet để tải dữ liệu và các tài nguyên cần thiết từ Hugging Face.

Script `scripts/download_data.py` chỉ phục vụ việc thu thập dữ liệu gốc từ Yahoo Finance, không cần chạy lại trong quy trình thực nghiệm thông thường.

## 8. Build Jupyter Book

Đồ án sử dụng Jupyter Book 2 với cấu hình MyST.

Yêu cầu cài đặt Node.js và npm. Workflow triển khai sử dụng Node.js 22.

Cài đặt Jupyter Book:

```bash
npm install -g jupyter-book
```

Khởi chạy Jupyter Book trên môi trường local:

```bash
cd book
jupyter-book start
```

Build báo cáo dưới dạng HTML:

```bash
jupyter-book build --html
```

Kết quả build được lưu tại `book/_build/html/`.

## 9. Triển khai GitHub Pages

Repository sử dụng GitHub Actions để tự động build và triển khai Jupyter Book lên GitHub Pages.

Workflow được định nghĩa tại `.github/workflows/deploy.yml` và được kích hoạt khi:

- Có commit được push lên nhánh `main`.
- Người dùng kích hoạt workflow thủ công.

Quy trình triển khai gồm các bước:

1. Checkout repository.
2. Thiết lập GitHub Pages và Node.js.
3. Cài đặt Jupyter Book.
4. Build nội dung báo cáo dưới dạng HTML.
5. Upload artifact.
6. Triển khai lên GitHub Pages.

## 10. Khả năng tái lập kết quả

- Dữ liệu chuỗi thời gian được lưu trữ trên Hugging Face.
- Dữ liệu văn bản được tải từ dataset công khai của Stanford NLP.
- Phiên bản các thư viện được quản lý thông qua `requirements.txt`.
- Mã nguồn và kết quả thực nghiệm được trình bày trong các notebook.
- Quá trình build và triển khai báo cáo được tự động hóa bằng GitHub Actions.

## 11. Tài liệu tham khảo

1. [Đề bài đồ án Tiền xử lý dữ liệu — HCMUS](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)
2. [Yahoo Finance](https://finance.yahoo.com/)
3. [AAPL Time Series Dataset](https://huggingface.co/datasets/khoatran1836/aapl-timeseries-2020-2024)
4. [IMDB Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)
5. Maas, A. L., et al. (2011). [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/).
6. [Jupyter Book Documentation](https://jupyterbook.org/)
7. [Hugging Face Documentation](https://huggingface.co/docs)

---

Đồ án được thực hiện phục vụ mục đích học tập và nghiên cứu trong môn Khai thác dữ liệu và ứng dụng.