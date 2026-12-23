# Phân vùng Polyp nội soi đại tràng với MiniUNet (Kvasir-SEG)

Đồ án cài đặt quy trình huấn luyện, đánh giá và demo phân vùng ảnh y tế (semantic segmentation) phát hiện polyp nội soi đại tràng trên bộ dữ liệu **Kvasir-SEG** bằng kiến trúc **MiniUNet** (PyTorch).

## 1. Kiến trúc & Thiết lập chính

- **Mô hình:** `MiniUNet` (độ sâu 3 tầng, khối `DoubleConv` và Skip Connections).
- **Dữ liệu:** Kvasir-SEG (chuyển đổi RGB, thay đổi kích thước về `256 × 256`, chuẩn hóa và phân ngưỡng mask nhị phân).
- **Chia tập dữ liệu (6 – 2 – 2):** Train `600` ảnh | Validation `200` ảnh | Test `200` ảnh.
- **Hàm mất mát:** Kết hợp `BCE + Dice Loss`.
- **Môi trường:** Windows, Conda (`medical_ai`), PyTorch (CUDA).
- **Siêu tham số huấn luyện:** Xem trực tiếp trong `train.py`.

## 2. Kết quả thực nghiệm

Số liệu trích xuất từ `outputs/summary.json` tại checkpoint tốt nhất (`outputs/best_model.pth`):

| Chỉ số | Giá trị |
| :--- | :---: |
| Best Epoch | 25 |
| Best Validation Dice | **0.6891** |
| Test Loss | 0.3363 |
| Test Dice | **0.6677** |
| Test IoU | **0.5449** |

### Minh họa kết quả

**Kiểm tra dữ liệu đầu vào:**
![Kiểm tra dữ liệu bước 1](check_step1.png)

**Biểu đồ quá trình huấn luyện:**
![Learning Curves](outputs/learning_curves.png)

**Dự đoán trên tập Test:**
![Predictions](outputs/predictions.png)

## 3. Cấu trúc thư mục

```text
phan-vung-polyp-unet-kvasir/
├── data.py                  # Tiền xử lý và chia tập dữ liệu Kvasir-SEG (6-2-2)
├── model.py                 # Định nghĩa kiến trúc MiniUNet
├── train.py                 # Huấn luyện (BCE + Dice), lưu best_model.pth và đánh giá Test
├── visualize.py             # Vẽ biểu đồ học (learning curves) và ảnh dự đoán
├── demo_pick_one.py         # Demo tương tác: chọn 1 ảnh bất kỳ để dự đoán trực tiếp
├── check_step1.png          # Ảnh kiểm tra cặp ảnh gốc – mask sau tiền xử lý
├── outputs/
│   ├── best_model.pth       # Trọng số mô hình tốt nhất (epoch 25)
│   ├── history.json         # Lịch sử loss và metric qua từng epoch
│   ├── summary.json         # Tổng hợp kết quả đánh giá cuối cùng
│   ├── learning_curves.png  # Đồ thị loss và Dice/IoU
│   └── predictions.png      # Minh họa kết quả phân vùng
├── .gitignore
└── README.md
```

*(Thư mục ảnh gốc `dataset/` và dữ liệu mảng `.npy` trong `data/` không được đẩy lên GitHub để tuân thủ giới hạn dung lượng.)*

## 4. Dữ liệu & Cách chạy lại

1. **Chuẩn bị dữ liệu:** Tải bộ **Kvasir-SEG** (gồm thư mục `images/` và `masks/`) và đặt vào `dataset/` trong thư mục gốc dự án *(https://drive.google.com/file/d/17y7BLvP6tC7fQbptHXjnePcE_SObhvEm/view?usp=sharing)*.
2. **Kích hoạt môi trường:**
   ```bash
   conda activate medical_ai
   ```
3. **Chạy lần lượt theo thứ tự:**
   ```bash
   python data.py
   python train.py
   python visualize.py
   ```
4. **Chạy demo tương tác (chọn 1 ảnh bất kỳ trên máy):**
   ```bash
   python demo_pick_one.py
   ```

## 5. Thông tin tác giả

- **Thực hiện:** [Nguyễn Văn Nhất / Đặng Minh Phúc]
                 [DTN255748017 / DTN255748027]
- **Học phần:** [Công cụ và nền tảng lập trình trí tuệ nhân tạo]