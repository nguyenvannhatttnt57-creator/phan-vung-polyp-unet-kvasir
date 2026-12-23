import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Lưu ảnh trực tiếp ra file, không mở popup dễ treo
import matplotlib.pyplot as plt

# ================= CẤU HÌNH =================
IMG_DIR = "dataset\images"   # Sửa đúng đường dẫn thư mục ảnh trên máy bạn
MASK_DIR = "dataset\masks"   # Sửa đúng đường dẫn thư mục mask trên máy bạn
OUT_DIR = "data"
IMG_SIZE = 256                  # Kích thước tự chọn cho bài toán (chia hết nhiều lần cho 2, vừa RTX 4050)
SEED = 42

TRAIN_RATIO = 0.60              # 60% -> ~600 ảnh
VAL_RATIO = 0.20                # 20% -> ~200 ảnh (phần còn lại 20% -> ~200 ảnh Test)
# ============================================

if not os.path.isdir(IMG_DIR) or not os.path.isdir(MASK_DIR):
    raise FileNotFoundError(
        f"Không tìm thấy thư mục '{IMG_DIR}' hoặc '{MASK_DIR}'. Hãy sửa lại đường dẫn ở phần CẤU HÌNH!"
    )

# --- BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU ---
valid_ext = (".jpg", ".jpeg", ".png")
file_names = sorted(set(os.listdir(IMG_DIR)) & set(os.listdir(MASK_DIR)))
file_names = [f for f in file_names if f.lower().endswith(valid_ext)]

if len(file_names) == 0:
    raise FileNotFoundError("Không tìm thấy cặp ảnh - mask nào khớp tên!")

images = []
masks = []

for i, name in enumerate(file_names, start=1):
    img = cv2.imread(os.path.join(IMG_DIR, name))
    mask = cv2.imread(os.path.join(MASK_DIR, name), cv2.IMREAD_GRAYSCALE)  # Chỉ MASK đọc 1 kênh xám
    if img is None or mask is None:
        continue

    # Giữ nguyên 3 kênh màu RGB (đổi từ BGR của OpenCV sang RGB) để giữ thông tin màu sắc niêm mạc
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Ảnh resize mượt (LINEAR); mask resize giữ biên sắc (NEAREST)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    # Nhị phân hóa mask về đúng 0 (nền) và 1 (polyp), loại bỏ nhiễu xám của file .jpg
    mask = (mask > 127).astype(np.uint8)

    images.append(img)
    masks.append(mask)

    if i % 200 == 0 or i == len(file_names):
        print(f"Đã xử lý {i}/{len(file_names)} ảnh...")

# Lưu dạng uint8 (0..255) cho nhẹ RAM & ổ cứng; việc chia / 255.0 về [0, 1] làm trong Dataset ở File 3
X = np.array(images, dtype=np.uint8)
y = np.array(masks, dtype=np.uint8)

print(f"\nHoàn tất Bước 1 | X: {X.shape}, y: {y.shape} | Giá trị mask: {np.unique(y).tolist()}")
print(f"Tỷ lệ pixel polyp trung bình: {y.mean() * 100:.2f}% (nền chiếm {(1 - y.mean()) * 100:.2f}%)")

# Lưu ảnh kiểm tra trực quan (mở check_step1.png trong VS Code để soi)
idx = 0
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(X[idx])
axes[0].set_title(f"Ảnh màu RGB ({IMG_SIZE}x{IMG_SIZE})")
axes[0].axis("off")

axes[1].imshow(y[idx], cmap="gray")
axes[1].set_title("Mask sạch (0 / 1)")
axes[1].axis("off")

overlay = X[idx].copy()
polyp_pixels = (y[idx] == 1)
overlay[polyp_pixels] = (
    0.6 * X[idx][polyp_pixels] + 0.4 * np.array([0, 255, 0])
).astype(np.uint8)
axes[2].imshow(overlay)
axes[2].set_title("Phủ mask xanh lá")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("check_step1.png", dpi=120)
plt.close()
print("Đã lưu ảnh kiểm tra: check_step1.png")

# --- BƯỚC 2: CHIA TRAIN / VAL / TEST THEO TỶ LỆ 6 - 2 - 2 ---
n = len(X)
rng = np.random.default_rng(SEED)
indices = rng.permutation(n)

n_train = int(TRAIN_RATIO * n)
n_val = int(VAL_RATIO * n)

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train + n_val]
test_idx = indices[n_train + n_val:]

os.makedirs(OUT_DIR, exist_ok=True)
np.save(os.path.join(OUT_DIR, "X_train.npy"), X[train_idx])
np.save(os.path.join(OUT_DIR, "y_train.npy"), y[train_idx])
np.save(os.path.join(OUT_DIR, "X_val.npy"), X[val_idx])
np.save(os.path.join(OUT_DIR, "y_val.npy"), y[val_idx])
np.save(os.path.join(OUT_DIR, "X_test.npy"), X[test_idx])
np.save(os.path.join(OUT_DIR, "y_test.npy"), y[test_idx])

print(f"\nHoàn tất Bước 2 (tỷ lệ 6-2-2) | Đã lưu vào '{OUT_DIR}/':")
print(f"  Train: {len(train_idx)} ảnh (học trọng số)")
print(f"  Val  : {len(val_idx)} ảnh (chấm sau mỗi epoch & chọn model tốt nhất)")
print(f"  Test : {len(test_idx)} ảnh (giấu kín, chỉ chấm 1 lần cuối cùng)")
