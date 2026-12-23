import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Tránh lỗi OMP Error #15 trên Windows

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # Lưu ảnh ra file, tránh xung đột giao diện với tkinter
import matplotlib.pyplot as plt

from model import MiniUNet

# ================= CẤU HÌNH =================
MODEL_PATH = "outputs/best_model.pth"
OUT_PATH = "outputs/demo_result.png"
IMG_SIZE = 256
THRESHOLD = 0.5
# ============================================


def pick_image_dialog():
    """Mở cửa sổ chọn file của Windows; trả về đường dẫn rỗng nếu bấm Cancel."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)  # Đẩy hộp thoại lên trên cùng VS Code
        root.update()
        path = filedialog.askopenfilename(
            title="Chọn 1 ảnh bất kỳ để kiểm tra MiniUNet",
            filetypes=[
                ("Tệp ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        root.destroy()
        return path
    except Exception as e:
        print(f"(Không mở được hộp thoại chọn file: {e})")
        return input("Dán đường dẫn ảnh (nhấn Enter để thoát): ").strip().strip('"')


def find_matching_mask(img_path, orig_h, orig_w):
    """Nếu ảnh nằm trong thư mục .../images/, tự tìm mask trùng tên ở .../masks/."""
    parent_dir = os.path.dirname(img_path)
    if os.path.basename(parent_dir).lower() != "images":
        return None
    candidate = os.path.join(
        os.path.dirname(parent_dir), "masks", os.path.basename(img_path)
    )
    if not os.path.isfile(candidate):
        return None
    m = cv2.imdecode(np.fromfile(candidate, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[:2] != (orig_h, orig_w):
        m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def main():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy trọng số '{MODEL_PATH}'. Hãy chạy step4_5_train.py trước!"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MiniUNet(in_ch=3, out_ch=1, base=32).to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Đã nạp mô hình trên {device}. Sẵn sàng chọn ảnh!")

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    abs_out = os.path.abspath(OUT_PATH)

    while True:
        img_path = pick_image_dialog()
        if not img_path:
            print("Đã thoát demo.")
            break

        # Đọc ảnh hỗ trợ cả đường dẫn có dấu tiếng Việt trên Windows
        img_bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"Không đọc được ảnh hợp lệ: {img_path}. Vui lòng chọn file khác.\n")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        # Tiền xử lý giống hệt lúc huấn luyện
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            probs_256 = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
            pred_256 = (probs_256 > THRESHOLD).astype(np.uint8)

        # Đưa heatmap và mask về lại kích thước ảnh gốc
        probs = cv2.resize(probs_256, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        pred_mask = cv2.resize(pred_256, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        overlay = img_rgb.copy()
        polyp_pixels = (pred_mask == 1)
        overlay[polyp_pixels] = (
            0.6 * img_rgb[polyp_pixels] + 0.4 * np.array([0, 255, 0])
        ).astype(np.uint8)

        gt_mask = find_matching_mask(img_path, orig_h, orig_w)

        # Vẽ 5 cột nếu tìm thấy mask thật, 4 cột nếu là ảnh ngoài
        if gt_mask is not None:
            inter = (gt_mask * pred_mask).sum()
            dice = (2.0 * inter + 1e-6) / (gt_mask.sum() + pred_mask.sum() + 1e-6)
            iou = (inter + 1e-6) / (gt_mask.sum() + pred_mask.sum() - inter + 1e-6)
            panels = [
                (img_rgb, f"Ảnh gốc ({orig_w}x{orig_h})", None),
                (gt_mask, "Mask thật", "gray"),
                (pred_mask, f"Dự đoán (ngưỡng {THRESHOLD})", "gray"),
                (overlay, "Phủ vùng polyp", None),
                (probs, "Heatmap xác suất", "jet"),
            ]
            fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
            header = f"{os.path.basename(img_path)} | Dice: {dice:.4f} | IoU: {iou:.4f}"
            print(f"\n[{os.path.basename(img_path)}] Dice: {dice:.4f} | IoU: {iou:.4f} | "
                  f"Diện tích dự đoán: {pred_mask.mean() * 100:.2f}%")
            print("  (Lưu ý: nếu chọn từ thư mục Kvasir-SEG/images gốc, ảnh có thể từng thuộc tập Train)")
        else:
            panels = [
                (img_rgb, f"Ảnh gốc ({orig_w}x{orig_h})", None),
                (probs, "Heatmap xác suất", "jet"),
                (pred_mask, f"Dự đoán (ngưỡng {THRESHOLD})", "gray"),
                (overlay, "Phủ vùng polyp", None),
            ]
            fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
            header = f"{os.path.basename(img_path)} | Diện tích polyp dự đoán: {pred_mask.mean() * 100:.2f}%"
            print(f"\n[{os.path.basename(img_path)}] Diện tích polyp dự đoán: {pred_mask.mean() * 100:.2f}%")

        for ax, (data, title, cmap) in zip(axes, panels):
            if cmap == "jet":
                im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            elif cmap == "gray":
                ax.imshow(data, cmap=cmap, vmin=0, vmax=1)
            else:
                ax.imshow(data)
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        plt.suptitle(header, fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig(abs_out, dpi=130)
        plt.close()

        print(f"Đã lưu kết quả: {abs_out}")
        try:
            os.startfile(abs_out)  # Tự mở ảnh bằng trình xem mặc định Windows
        except OSError:
            pass

        ans = input("\nNhấn Enter để chọn ảnh khác (hoặc gõ q rồi Enter để thoát): ").strip().lower()
        if ans == "q":
            break


if __name__ == "__main__":
    main()