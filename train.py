import os
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import MiniUNet

# ================= CẤU HÌNH =================
DATA_DIR = "data"
OUT_DIR = "outputs"
BATCH_SIZE = 8
EPOCHS = 25
LEARNING_RATE = 1e-3
SEED = 42
# ============================================


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PolypDataset(Dataset):
    """Đọc từng cặp ảnh-mask, đổi thứ tự kênh và chuẩn hóa ảnh về khoảng [0, 1]."""
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # (H, W, 3) uint8 -> (3, H, W) float32 trong khoảng [0, 1]
        img = torch.from_numpy(self.X[idx]).permute(2, 0, 1).float() / 255.0
        # (H, W) uint8 (0/1) -> (1, H, W) float32 (0.0/1.0)
        mask = torch.from_numpy(self.y[idx]).unsqueeze(0).float()
        return img, mask


# --- BƯỚC 4: THIẾT LẬP HÀM MẤT MÁT & CHỈ SỐ ĐÁNH GIÁ ---
def bce_dice_loss(logits, targets, smooth=1.0):
    """Kết hợp BCE Loss và Dice Loss để xử lý mất cân bằng giữa vùng polyp và nền."""
    bce = F.binary_cross_entropy_with_logits(logits, targets)

    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)  # Tính Dice trên từng ảnh rồi lấy trung bình batch
    intersection = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice_loss = 1.0 - ((2.0 * intersection + smooth) / (denom + smooth)).mean()

    return 0.5 * bce + 0.5 * dice_loss


def compute_metrics_sum(logits, targets, threshold=0.5, smooth=1e-6):
    """Tính tổng Dice Score và IoU của các ảnh trong batch để chia trung bình chính xác."""
    preds = (torch.sigmoid(logits) > threshold).float()
    dims = (1, 2, 3)
    inter = (preds * targets).sum(dim=dims)
    denom_dice = preds.sum(dim=dims) + targets.sum(dim=dims)
    denom_iou = denom_dice - inter

    dice = (2.0 * inter + smooth) / (denom_dice + smooth)
    iou = (inter + smooth) / (denom_iou + smooth)
    return dice.sum(), iou.sum()


def run_epoch(model, loader, optimizer, device, is_train=True):
    model.train() if is_train else model.eval()
    total_loss, total_dice, total_iou, total_samples = 0.0, 0.0, 0.0, 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for imgs, masks in loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            bs = imgs.size(0)

            if is_train:
                optimizer.zero_grad()

            logits = model(imgs)
            loss = bce_dice_loss(logits, masks)

            if is_train:
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                dice_sum, iou_sum = compute_metrics_sum(logits, masks)

            total_loss += loss.item() * bs
            total_dice += dice_sum.item()
            total_iou += iou_sum.item()
            total_samples += bs

    return (
        total_loss / total_samples,
        total_dice / total_samples,
        total_iou / total_samples,
    )


if __name__ == "__main__":
    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Thiết bị huấn luyện:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Nạp 3 tập đã chia từ Bước 2
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    pin = (device.type == "cuda")
    train_loader = DataLoader(PolypDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(PolypDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin)
    test_loader = DataLoader(PolypDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin)

    # Khởi tạo mô hình & bộ tối ưu Adam (thay cho model.compile bên Keras)
    model = MiniUNet(in_ch=3, out_ch=1, base=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        "train_loss": [], "val_loss": [],
        "train_dice": [], "val_dice": [],
        "train_iou": [],  "val_iou": [],
    }
    best_val_dice = -1.0
    best_epoch = 0
    best_model_path = os.path.join(OUT_DIR, "best_model.pth")

    # --- BƯỚC 5: HUẤN LUYỆN & ĐÁNH GIÁ VAL SAU MỖI EPOCH ---
    print(f"\nBắt đầu huấn luyện {EPOCHS} epochs (Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)})...")
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_dice, tr_iou = run_epoch(model, train_loader, optimizer, device, is_train=True)
        va_loss, va_dice, va_iou = run_epoch(model, val_loader, optimizer, device, is_train=False)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_dice"].append(tr_dice)
        history["val_dice"].append(va_dice)
        history["train_iou"].append(tr_iou)
        history["val_iou"].append(va_iou)

        marker = ""
        if va_dice > best_val_dice:
            best_val_dice = va_dice
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            marker = "  <-- Lưu trọng số tốt nhất"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {tr_loss:.4f} Dice: {tr_dice:.4f} | "
            f"Val Loss: {va_loss:.4f} Dice: {va_dice:.4f} IoU: {va_iou:.4f}{marker}"
        )

    with open(os.path.join(OUT_DIR, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Nạp lại BỘ TRỌNG SỐ TỐT NHẤT để chấm duy nhất 1 lần trên tập TEST
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_loss, test_dice, test_iou = run_epoch(model, test_loader, optimizer, device, is_train=False)

    summary = {
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "test_loss": test_loss,
        "test_dice": test_dice,
        "test_iou": test_iou,
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== KẾT QUẢ ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ===")
    print(f"Dùng trọng số từ Epoch tốt nhất: {best_epoch} (Val Dice: {best_val_dice:.4f})")
    print(f"Test Loss : {test_loss:.4f}")
    print(f"Test Dice : {test_dice:.4f}")
    print(f"Test IoU  : {test_iou:.4f}")
    print(f"Đã lưu trọng số & lịch sử train vào thư mục '{OUT_DIR}/'")