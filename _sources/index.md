# Đồ án Tiền xử lý Dữ liệu — Khai phá Dữ liệu

* **Tác giả:** Lê Nguyễn Quốc Bảo — MSSV 24127329
* **Kho mã nguồn:** [github.com/QBBs24/DataMining_Preprocessing](https://github.com/QBBs24/DataMining_Preprocessing)
* **Môi trường thực thi:** Python 3.12, Jupyter Book, NumPy, Pandas, Scikit-learn, SciPy, Statsmodels, imbalanced-learn, NLTK, Hugging Face `tokenizers`, `sentence-transformers` (PyTorch). Phiên bản được ghim trong `requirements.txt`.

---

## 1. Giới thiệu Đồ án

Chất lượng của một mô hình học máy phụ thuộc trực tiếp vào độ sạch và tính đúng đắn của không gian đặc trưng đầu vào. Đồ án này xây dựng một **hệ thống tiền xử lý dữ liệu khép kín, có kiểm chứng định lượng** trên hai cấu trúc dữ liệu phổ biến: **dữ liệu bảng** (Tabular Data) và **dữ liệu văn bản** (Text Data).

Toàn bộ cuốn book đi theo nguyên tắc **"chẩn đoán thống kê trước, tiền xử lý có kiểm soát sau"**:

1. **Khám phá (EDA):** dùng các kiểm định thống kê để chẩn đoán "khuyết tật" của dữ liệu thô, từ đó đưa ra giả thuyết và đề xuất xử lý.
2. **Tiền xử lý và đánh giá:** với mỗi kỹ thuật, thiết kế một thực nghiệm đối chứng, đo bằng thước đo khách quan rồi mới chốt cấu hình. Kết quả không cải thiện cũng được báo cáo như một kết quả.
3. **Tổng hợp:** đối chiếu các cấu hình đã chọn, rút ra bài học và hạn chế.

---

## 2. Dữ liệu và Nguyên tắc Tái sản xuất

Dữ liệu được tải tự động từ Hugging Face trong từng notebook và lưu đệm tại `data/` (không đưa dữ liệu thô vào repository).

| Miền dữ liệu | Tập dữ liệu gốc (Hugging Face) | Quy mô gốc | Tập mẫu phân tích | Bài toán |
| :--- | :--- | :---: | :---: | :--- |
| **Dữ liệu bảng** | [`LNQB/weatherAUS`](https://huggingface.co/datasets/LNQB/weatherAUS) | $145.460$ dòng $\times 23$ cột | $15.000$ bản ghi (phân tầng) | Dự báo ngày mai có mưa (`RainTomorrow`) |
| **Dữ liệu văn bản** | [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) | $50.000$ bài đánh giá | $15.000$ văn bản (phân tầng) | Phân loại cảm xúc (`negative` / `positive`) |

**Chống rò rỉ dữ liệu (Anti-Data Leakage):**

* Ở các chương tiền xử lý, dữ liệu được chia phân tầng **80% Train / 20% Test** ngay từ đầu, trước mọi phép biến đổi có học tham số.
* Mọi bước học tham số (điền khuyết, ngưỡng cắt ngọn, chuẩn hóa, mã hóa, chọn đặc trưng, tái cân bằng lớp, từ điển BPE, vector hóa, Word2Vec) chỉ `fit` trên Train. Tập Test chỉ dùng để `transform` và đánh giá, và không bao giờ được tái cân bằng.
* Các chương EDA mô tả thống kê trên toàn bộ mẫu vì chưa có bước học tham số. Riêng việc chọn biến giữ lại trong các cặp biến đa cộng tuyến ở Chương 1 có dùng tương quan với nhãn tính trên toàn mẫu; điều này được ghi rõ ngay tại chương đó.

---

## 3. Toàn cảnh Quy trình

```text
 DỮ LIỆU BẢNG (weatherAUS)              DỮ LIỆU VĂN BẢN (IMDB)
 ─────────────────────────              ───────────────────────
 Chương 1  EDA chẩn đoán     ──┐        Chương 3  EDA chẩn đoán     ──┐
 Chương 2  Tiền xử lý + đo   ◄─┘        Chương 4  Tiền xử lý + đo   ◄─┘
                        └────────┬───────────┘
                           Chương 5  Thảo luận và đánh giá tổng hợp
```

| Chương | Vai trò | Nội dung chính |
| :--- | :--- | :--- |
| [Chương 1](01_EDA_tabular.ipynb) | Chẩn đoán dữ liệu bảng | Kiểm định phân phối chuẩn, tương quan và đa cộng tuyến, phân tích cơ chế khuyết dữ liệu (Little’s MCAR Test) |
| [Chương 2](02_preprocessing_tabular.ipynb) | Tiền xử lý dữ liệu bảng | Điền khuyết, ngoại lai, chuẩn hóa, mã hóa biến phân loại, chọn và giảm chiều đặc trưng, xử lý mất cân bằng lớp |
| [Chương 3](03_EDA_text.ipynb) | Chẩn đoán dữ liệu văn bản | Phân phối độ dài, từ vựng phổ biến và độ phong phú từ vựng, định luật Zipf |
| [Chương 4](04_preprocessing_text.ipynb) | Tiền xử lý và biểu diễn văn bản | Làm sạch văn bản, tokenization, stop words, stemming / lemmatization, BoW / TF-IDF / Word2Vec, Sentence Transformer |
| [Chương 5](report.md) | Tổng hợp | Các cấu hình đã chọn, so sánh giữa hai miền dữ liệu, bài học và hướng mở rộng |

---

## 4. Điểm nhấn Cài đặt Thuật toán

Để hạn chế phụ thuộc vào thư viện ngoài, các thuật toán không có sẵn trong thư viện cơ bản được tự cài đặt bằng NumPy, Pandas, Scikit-learn và Matplotlib:

1. **Little’s MCAR Test** (`littles_mcar_test` — Chương 1): vòng lặp Expectation-Maximization ước lượng $\hat{\boldsymbol{\mu}}$, $\hat{\boldsymbol{\Sigma}}$ trên dữ liệu khuyết, rồi tính thống kê $\chi^2$ theo từng mẫu hình thiếu dữ liệu.
2. **Bộ mã hóa Nhị phân** (`CustomBinaryEncoder` — Chương 2): kế thừa `BaseEstimator` và `TransformerMixin`, tách bit bằng phép dịch bit trên mảng NumPy.
3. **Trình dựng Đám mây Từ** (`render_custom_wordcloud` — Chương 3): đặt từ theo đường xoắn ốc Archimedean kết hợp kiểm tra va chạm hộp bao.
4. **Word2Vec Skip-gram** (`SkipGramWord2Vec` — Chương 4): Skip-gram với Negative Sampling bằng NumPy, gồm khử mẫu từ tần suất cao, lấy mẫu âm theo $U(w)^{3/4}$, cửa sổ ngữ cảnh động và cập nhật theo mini-batch.

---

## 5. Cách Chạy lại

```bash
pip install -r requirements.txt
jupyter-book build book/ --all
```

Mỗi notebook tự tải dữ liệu nếu chưa có trong `data/`, nên có thể chạy độc lập. Lần chạy đầu cần mạng (dữ liệu, tài nguyên NLTK, mô hình Sentence Transformer). Kết quả thực thi được lưu đệm nên các lần build sau nhanh hơn. Mọi thành phần ngẫu nhiên dùng `random_state=42`.