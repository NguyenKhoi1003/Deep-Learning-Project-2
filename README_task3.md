# Task 3 — Nhận diện mã container

README này mô tả `task3_preprocessing.ipynb` và `task3_model.py` đang có trong fork. Task 3 dùng TensorFlow/Keras và dữ liệu ảnh + XML localization.

## Dữ liệu và preprocessing

Đặt dataset theo cấu trúc:

```text
Data/acclr_dataset/
  localization/images/*.jpg
  localization/labels/*.xml
  recognition/images_with_labels/*.jpg
```

Chạy `task3_preprocessing.ipynb` từ root repo, lần lượt Run All. Notebook đọc ảnh và XML Pascal VOC, đối chiếu nhãn/bounding box, lọc nhãn sai mẫu `4 chữ + 7 số`, bbox thiếu hoặc ngoài ảnh và các record trùng. Chia danh sách mã container 70/15/15 với seed 42 để một mã không xuất hiện ở nhiều split.

Ảnh được crop theo bbox; crop dọc được xoay 90° ngược chiều kim đồng hồ. Resize giữ tỷ lệ rồi padding trắng thành RGB 64 × 512. Kết quả ở `outputs/task3/`:

- `crops/*.png`, `processed_manifest.csv`: ảnh đầu vào và split/nhãn/đường dẫn.
- `character_vocabulary.json`: ánh xạ ký tự học từ train; ID 0 được dành cho blank từ notebook.
- `manifest.csv`, `manifest_all_records.csv`, `reports/`: bảng kiểm tra và thống kê dữ liệu.

Notebook còn có phần kiểm tra CTC từ quá trình chuẩn bị dữ liệu; model hiện tại dự đoán 11 vị trí bằng cross-entropy. Kiểm tra đường dẫn `crop_path` trong manifest tồn tại trên máy hiện tại trước khi train; chạy lại notebook nếu cần tạo lại đường dẫn.

## Môi trường và chạy model

Tạo môi trường riêng để dùng dependency TensorFlow của Task 3:

```powershell
python -m venv .venv_task3
.\.venv_task3\Scripts\python.exe -m pip install tensorflow numpy pandas scikit-learn Pillow matplotlib jupyterlab
.\.venv_task3\Scripts\python.exe -m jupyterlab
# Chạy Run All task3_preprocessing.ipynb rồi:
.\.venv_task3\Scripts\python.exe -u task3_model.py
```

`requirements.txt` hiện có trong fork chưa liệt kê đủ các thư viện được import bởi Task 3; lệnh trên bổ sung chúng. File requirements có hậu tố `task2_khoinguyen` dành cho Task 2.

Model tải các split từ `processed_manifest.csv`, đọc RGB và chuẩn hóa pixel bằng `Rescaling(1/255)`. Augmentation chỉ ở train. Kiến trúc: CNN → chuỗi cột đặc trưng → BiLSTM encoder → RepeatVector(11) → LSTM decoder → attention lên encoder → softmax mỗi vị trí. Loss là sparse categorical cross-entropy; tối đa 80 epoch, batch 32; early stopping patience 15, giảm learning rate patience 6.

Hậu xử lý giới hạn loại ký tự theo vị trí và kiểm tra checksum, thử thay một ký tự bằng lựa chọn tiếp theo khi mã chưa hợp lệ. Trọng số/log/kết quả của model hiện tại ở `outputs/task3/model_attention/`:

- `best.weights.h5`: trọng số sau khi early stopping khôi phục epoch tốt nhất.
- `training_log.csv`, `vocabulary.json`, `evaluation_results.json`.

## Đọc kết quả

Ưu tiên exact match toàn mã và sai ký tự. Trường `CER` trong code hiện tại được tính bằng tỷ lệ vị trí sai trên chuỗi dài cố định 11; chưa dùng Levenshtein edit distance. MAE/RMSE/R²/NSE hiện được code tính trên ID ký tự, phụ thuộc cách đánh số lớp và không phản ánh trực tiếp chất lượng OCR. README này không gán kết quả thử nghiệm Task 3 ở workspace khác cho model của fork; xem JSON của từng lượt đã lưu để lấy số liệu tương ứng.
