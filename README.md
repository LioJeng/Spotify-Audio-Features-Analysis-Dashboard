# Spotify Audio Features Analysis Dashboard

Dashboard Streamlit minh họa việc khám phá và phân tích bộ dữ liệu Spotify Audio Features.

## Nội dung

- Tổng quan số lượng bài hát, thuộc tính và thể loại.
- Xem phân phối một số đặc trưng âm thanh.
- Xem 10 thể loại có nhiều bản ghi nhất.
- Phân cụm K-Means trên 6 đặc trưng âm thanh; xem biểu đồ mẫu và giá trị trung bình theo cụm.
- Đánh giá Logistic Regression phân loại bài hát có `popularity >= 60`, gồm accuracy, precision, recall, F1-score, confusion matrix và hệ số mô hình. Tập kiểm tra được tách theo `track_id` để tránh cùng bài hát nằm ở cả tập huấn luyện và kiểm tra; `class_weight="balanced"` hỗ trợ xử lý chênh lệch số lượng hai nhãn.

Hệ số mô hình thể hiện mối liên hệ trong dữ liệu, không chứng minh quan hệ nhân quả. Bảng xếp hạng thể loại dựa trên số bản ghi, không phải mức popularity.

## Dữ liệu

Ứng dụng đọc `data/SpotifyFeatures.csv` (232.725 dòng, 18 cột), bộ dữ liệu [Ultimate Spotify Tracks Dataset trên Kaggle](https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db). Dữ liệu gồm thể loại, nghệ sĩ, tên bài hát, popularity và các thuộc tính âm thanh.

Dashboard dùng CSV gốc. Notebook và các file CSV/XLSX đã xử lý trong `data/` là tài liệu/kết quả phân tích riêng, không phải đầu vào của dashboard. Bộ dữ liệu không có trường ngày/năm nên dashboard không phân tích xu hướng theo thời gian.

## Cấu trúc dự án

```text
.
├── README.md
├── data/
│   ├── SpotifyFeatures.csv
│   ├── SpotifyFeatures.ipynb
│   └── ...các file dữ liệu/kết quả phân tích...
└── src/
    ├── app.py
    └── requirements.txt
```

## Cài đặt và chạy

Cần Python 3.9 trở lên. Chạy từ thư mục gốc của dự án.

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/requirements.txt
streamlit run src/app.py
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r src/requirements.txt
streamlit run src/app.py
```

Mở [http://localhost:8501](http://localhost:8501) sau khi Streamlit khởi động. Ứng dụng lấy đường dẫn CSV tương đối theo vị trí của `src/app.py`, không phụ thuộc thư mục hiện tại.

## Công nghệ

- Python, Streamlit
- Pandas, NumPy
- Matplotlib
- Scikit-learn

## Giới hạn

Đây là dashboard phân tích minh họa, không phải dịch vụ dự đoán thời gian thực. Các kết quả phản ánh bộ dữ liệu đang dùng và không nên được diễn giải như kết luận nhân quả hoặc xu hướng hiện tại.
