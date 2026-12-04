# Task 2 — Dự báo Production 5 giờ liên tiếp — Khoi Nguyen

## Các file và kết quả

| File/thư mục | Nội dung |
|---|---|
| `task2_model_khoinguyen.py` | V1 Python độc lập: LSTM encoder–decoder và cross-attention |
| `task2_model_khoinguyen.ipynb` | V1 notebook đã có output, lưu checkpoint và dự báo |
| `task2_model_v2_khoinguyen.py` | V2: hai LSTM encoder, dropout, decoder nhận lịch tương lai, attention và residual forecast |
| `task2_preprocessing_khoinguyen.py` | Tiền xử lý dùng chung và CLI xuất dữ liệu |
| `task2_preprocessing_khoinguyen.ipynb` | EDA, audit DST, preprocessing và kiểm tra cửa sổ |
| `task2_metrics_khoinguyen.py` | R²/NSE/MAE/RMSE và baseline |
| `outputs/task2_khoinguyen/` | CSV theo split, NPZ cửa sổ, scaler, metadata, audit DST, baseline validation |
| `outputs/task2_model_khoinguyen/` | Checkpoint v1 notebook, log train, cấu hình, test metrics/dự báo và biểu đồ |
| `outputs/task2_python_khoinguyen/` | Checkpoint/kết quả v1 đã lưu, bảng baseline, HTML và biểu đồ |
| `outputs/task2_v2_khoinguyen/` | Hai lượt v2: checkpoint, scaler, cấu hình, log, metric/dự báo validation/test và biểu đồ |

`Energy Production Dataset.csv` được kèm để chạy lại. `task2_artifacts_khoinguyen.json` ghi đường dẫn nguồn, đường dẫn mới, kích thước và SHA-256 của CSV cùng toàn bộ artifact. Các file kết quả và snapshot source bên trong từng lượt chạy giữ nguyên byte gốc; tên/đường dẫn cũ trong log, HTML, notebook output và snapshot phản ánh workspace lúc train. Dùng các file có hậu tố ở root để chạy lại với đường dẫn mới. Tên checkpoint/scaler bên trong thư mục kết quả được giữ để bảo toàn các lượt chạy đã lưu.

## Môi trường

Bản đã chạy dùng Python 3.12, Keras 3 với backend PyTorch; đặt backend trước khi import Keras. Tạo môi trường riêng cho Task 2 tại root repo:

```powershell
python -m venv .venv_task2
.\.venv_task2\Scripts\python.exe -m pip install -r requirements_task2_khoinguyen.txt
.\.venv_task2\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

Máy có NVIDIA GPU tương thích có thể thay nguồn wheel CPU bằng `https://download.pytorch.org/whl/cu128`. `requirements_lock_task2_khoinguyen.txt` là bản khóa môi trường Windows/Python 3.12 đã dùng; bản CUDA có thể cài với `pip install -r requirements_lock_task2_khoinguyen.txt --extra-index-url https://download.pytorch.org/whl/cu128`.

## Chạy lại

Chạy từ root repo:

```powershell
.\.venv_task2\Scripts\python.exe task2_preprocessing_khoinguyen.py
.\.venv_task2\Scripts\python.exe -u task2_model_v2_khoinguyen.py
.\.venv_task2\Scripts\python.exe -u task2_model_khoinguyen.py
.\.venv_task2\Scripts\python.exe -m pytest -q tests/test_task2_khoinguyen.py tests/test_task2_v2_khoinguyen.py
```

V2 tự chạy preprocessing, không cần chạy notebook trước. Mỗi lượt v2 tạo thư mục mới `outputs/task2_v2_khoinguyen/YYYYMMDD_HHMMSS/`. V1 Python mặc định chỉ in metric; để bật khối lưu cuối file, xóa hai dòng ba dấu nháy kép có chú thích `///`. V1 notebook luôn có khối lưu kết quả. Chạy lại preprocessing hoặc notebook sẽ ghi lại các artifact tương ứng.

Mở notebook trong JupyterLab và chọn kernel môi trường vừa tạo:

```powershell
.\.venv_task2\Scripts\python.exe -m ipykernel install --prefix .venv_task2 --name renewable-energy --display-name "Task 2 Khoi Nguyen"
.\.venv_task2\Scripts\python.exe -m jupyterlab
```

Có thể chạy notebook bằng `scripts/run_notebook_khoinguyen.py <tên_notebook>`; script dùng kernel `renewable-energy`, tìm trong `.venv_task2/share/jupyter`. Script `scripts/check_environment_khoinguyen.py` kiểm tra một bước forward/backward trên batch thật, không phải train đầy đủ.

## Dữ liệu và giao thức đánh giá

CSV có 51.864 dòng. `Europe/Paris` và đơn vị MWh là giả định cần đối chiếu tài liệu nguồn. Chuyển trục thời gian sang UTC; calendar sin/cos giờ/ngày trong năm được tính theo giờ địa phương. Có 12 dòng giờ mùa thu trùng mà CSV đã xáo trộn không cho biết thứ tự; giữ để audit, không lấy trung bình/nội suy. Loại mọi cửa sổ đi qua slot thiếu.

Chia thời gian 70/15/15 trước khi tạo cửa sổ. Scaler chỉ fit Production trên train. Đầu vào `(N,24,5)` gồm Production và bốn feature lịch; nhãn `(N,5,1)`. Cả năm target phải thuộc cùng split; lịch sử đã quan sát ở split trước được phép dùng khi dự báo rolling origin. Không đưa Production hoặc Source tương lai vào input.

| Split | Dòng UTC | Cửa sổ hợp lệ |
|---|---:|---:|
| Train | 36.304 | 36.156 |
| Validation | 7.780 | 7.746 |
| Test | 7.780 | 7.746 |

Checkpoint/early stopping chọn theo validation. Metric tính sau inverse scaling theo từng horizon và pooled toàn bộ cặp dự báo; R² và NSE trùng công thức trong cách tính này.

## Kết quả đã lưu

Trên cùng 7.746 cửa sổ test, số pooled theo đơn vị gốc:

| Model | R²/NSE | MAE | RMSE |
|---|---:|---:|---:|
| Persistence | 0,6314 | 1.720,22 | 2.460,07 |
| Seasonal 24 giờ | 0,1516 | 2.772,61 | 3.732,38 |
| V1 đã lưu | 0,7273 | 1.593,98 | 2.116,00 |
| V2 — `20261201_215553` | 0,8191 | 1.142,50 | 1.723,40 |

V1 notebook dừng sau 12 epoch, khôi phục epoch 7. V2 bản `20261201_215553` có 89.154 tham số, train 19 epoch, checkpoint tốt nhất epoch 11; kết quả xác minh đã lưu ghi 38.730 dự báo test, không có dự báo âm. Bản thử `20261201_215015` vẫn được giữ và có 5 dự báo âm; bản sau thêm giới hạn không âm theo đơn vị gốc. Đọc `result.json`, `verification.json`, `test_comparison.csv` và các CSV dự báo để đối chiếu.

Đây là kết quả một seed; v2 thay đổi nhiều thành phần cùng lúc, chưa tách tác dụng của từng thay đổi. Các kết quả được chuyển từ workspace đã train, không phải kết quả của một lần train mới khi upload.

## Tải checkpoint v2

```python
import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import joblib

run = "outputs/task2_v2_khoinguyen/20261201_215553"
model = keras.models.load_model(f"{run}/best_model.keras", compile=False)
scaler = joblib.load(f"{run}/target_scaler.joblib")
# model.predict([X, future_calendar]): X=(N,24,5), future_calendar=(N,5,4)
# inverse_target(prediction, scaler) từ task2_preprocessing_khoinguyen.
```
