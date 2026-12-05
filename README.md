# Đồ án Tiền xử lý Dữ liệu — Khai phá Dữ liệu

## Họ tên và MSSV

- **Họ tên:** Lê Nguyễn Quốc Bảo
- **MSSV:** 24127329

## Mô tả tập dữ liệu

Đồ án thực hiện EDA chuyên sâu và pipeline tiền xử lý có đánh giá định lượng trên **một tập dữ liệu dạng bảng** và **một tập dữ liệu dạng văn bản**. Cả hai tập đều được tải tự động từ Hugging Face ngay trong notebook (được liệt kê ở mục *Link tài nguyên ngoài*), không đưa dữ liệu thô vào repository.

### Dữ liệu bảng: `weatherAUS` (Chương 1 và Chương 2)

| Mục | Mô tả |
| :--- | :--- |
| **Nội dung** | Quan trắc thời tiết hằng ngày tại 49 trạm khí tượng ở Úc (từ 2007-11-01 đến 2017-06-25). Nguồn gốc là bộ "Rain in Australia"; bản dùng trong đồ án được lưu tại Hugging Face `LNQB/weatherAUS`. |
| **Quy mô** | 145.460 dòng × 23 cột; còn 142.193 dòng sau khi loại các dòng thiếu nhãn. |
| **Tập mẫu phân tích** | 15.000 dòng, lấy mẫu phân tầng theo nhãn (`random_state=42`). |
| **Thuộc tính** | 17 thuộc tính số (gồm `Month` trích từ `Date`) và 5 thuộc tính phân loại: `Location` (49 hạng mục), `WindGustDir`, `WindDir9am`, `WindDir3pm` (16 hạng mục mỗi cột), `RainToday` (2 hạng mục). |
| **Giá trị thiếu** | 20 cột có giá trị thiếu, nhiều cột thiếu tới 38–49% (`Sunshine` ≈ 48,6%, `Evaporation` ≈ 43,1%, `Cloud3pm` ≈ 40,4%, `Cloud9am` ≈ 38,1% trên tập sample 15.000 dòng). |
| **Nhãn** | `RainTomorrow` ∈ {0, 1} (ngày mai có mưa), mất cân bằng: 77,58% / 22,42% (≈ 3,46 : 1). |
| **Chia tập** | Train / Test = 80% / 20% (12.000 / 3.000 dòng), phân tầng, thực hiện ở đầu Chương 2 trước mọi phép biến đổi có học tham số. |

### Dữ liệu văn bản: IMDB Movie Reviews (Chương 3 và Chương 4)

| Mục | Mô tả |
| :--- | :--- |
| **Nội dung** | 50.000 bài đánh giá phim, ghép từ hai tập `train` (25.000) và `test` (25.000) của Hugging Face `stanfordnlp/imdb`. |
| **Tập mẫu phân tích** | 15.000 văn bản, lấy mẫu phân tầng (`random_state=42`), cân bằng 7.500 `positive` / 7.500 `negative`, không có giá trị thiếu. |
| **Nhãn** | Cảm xúc: `negative` (0) / `positive` (1). |
| **Chia tập** | Train / Test = 80% / 20% (12.000 / 3.000 văn bản), phân tầng, thực hiện ở đầu Chương 4. |

### Các thuật toán tự cài đặt

Đồ án chỉ dùng các thư viện được phép (NumPy, Pandas, Matplotlib, Seaborn, SciPy, scikit-learn, statsmodels, missingno, imbalanced-learn, NLTK, `tokenizers`, `sentence-transformers`, PyTorch và `datasets` cùng `tqdm`, 1 phụ thuộc của datasets). Các phương pháp không có sẵn trong những thư viện này được tự cài đặt:

- **Little's MCAR Test** (`littles_mcar_test`, Chương 1): vòng lặp EM tự viết bằng NumPy/SciPy.
- **Mã hóa nhị phân** (`CustomBinaryEncoder`, Chương 2): lớp tương thích scikit-learn, tách bit bằng phép dịch bit trên NumPy.
- **Word cloud** (`render_custom_wordcloud`, Chương 3): đặt từ theo đường xoắn ốc, kiểm tra va chạm hộp bao, vẽ bằng Matplotlib.
- **Word2Vec** (`SkipGramWord2Vec`, Chương 4): Skip-gram với Negative Sampling, cài đặt bằng NumPy.

## Hướng dẫn cài đặt môi trường và build book

### Cấu trúc repository

```text
.
├── book/
│   ├── _config.yml                  # cấu hình Jupyter Book (cache, timeout)
│   ├── _toc.yml                     # mục lục
│   ├── index.md                     # trang mở đầu
│   ├── 01_EDA_tabular.ipynb         # Chương 1: EDA dữ liệu bảng
│   ├── 02_preprocessing_tabular.ipynb
│   ├── 03_EDA_text.ipynb            # Chương 3: EDA dữ liệu văn bản
│   ├── 04_preprocessing_text.ipynb
│   └── report.md                    # Chương 5: tổng kết, so sánh, thảo luận
├── data/                            # tự sinh khi chạy notebook, không push lên Git
│   ├── raw/                         # weatherAUS.csv, imdb_50k.csv
│   └── processed/                   # tập mẫu, dữ liệu đã tiền xử lý, embedding đã lưu đệm
├── requirements.txt
└── README.md
```

### Hướng dẫn cài đặt môi trường

Yêu cầu: **Python 3.12** (đã chạy với Python 3.12.12) và kết nối Internet ở lần chạy đầu tiên. Không cần GPU (Sentence Transformer tự dùng CPU nếu không có CUDA).

```bash
git clone https://github.com/QBBs24/DataMining_Preprocessing.git
cd DataMining_Preprocessing

py -3.12 -m venv .venv

# For Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# For Windows (CMD)
.venv\Scripts\activate.bat

# For macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Hướng dẫn build book

```bash
jupyter-book build book/ --all
```

Kết quả nằm ở `book/_build/html/index.html`. Một số lưu ý:

- **Dữ liệu và tài nguyên tự tải ở lần chạy đầu:** các notebook tự tải dữ liệu từ Hugging Face vào `data/raw/`, rồi lưu tập mẫu và dữ liệu đã tiền xử lý vào `data/processed/`. Ngoài ra còn tải dữ liệu NLTK (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger`, `averaged_perceptron_tagger_eng`) và mô hình `all-MiniLM-L6-v2`. Nếu file đã có trên đĩa thì notebook bỏ qua bước tải.
- **Thời gian:** lần build đầu thực thi cả 4 notebook nên có thể lâu (các bước nặng nhất là điền khuyết MICE/k-NN, RFECV, huấn luyện `SkipGramWord2Vec` và mã hóa Sentence Transformer). `_config.yml` đặt `execute_notebooks: cache` và `timeout: 900` (giây cho mỗi cell), nên các lần build sau chỉ chạy lại notebook đã thay đổi. Embedding của Sentence Transformer cũng được lưu đệm (`data/processed/imdb_minilm_*.npy`).
- **Tái lập:** mọi bước ngẫu nhiên dùng `RANDOM_STATE = 42`.
- **Chạy riêng từng notebook:** đặt thư mục làm việc là `book/` vì notebook dùng đường dẫn tương đối `../data/...`.
- **Build lại từ đầu:** chạy `jupyter-book clean book/ --all`. Xóa thêm thư mục `data/` nếu muốn tải lại dữ liệu.
- **Xuất bản lên GitHub Pages:** sau khi build, chạy `ghp-import -n -p -f book/_build/html` (đẩy lên nhánh `gh-pages`).

## Link tài nguyên ngoài

- Tập dữ liệu bảng `weatherAUS`: https://huggingface.co/datasets/LNQB/weatherAUS
- Tập dữ liệu văn bản IMDB: https://huggingface.co/datasets/stanfordnlp/imdb
- Mã nguồn: https://github.com/QBBs24/DataMining_Preprocessing

## Link GitHub Pages

- https://qbbs24.github.io/DataMining_Preprocessing