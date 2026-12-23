import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import MiniUNet

# ================= CẤU HÌNH =================
DATA_DIR = "data"
OUT_DIR = "outputs"
NUM_SAMPLES = 4
# ============================================

with open(os.path.join(OUT_DIR, "history.json"), "r", encoding="utf-8") as f:
    history = json.load(f)

with open(os.path.join(OUT_DIR, "summary.json"), "r", encoding="utf-8") as f:
    summary = json.load(f)

epochs = range(1, len(history["train_loss"]) + 1)
best_epoch = summary["best_epoch"]

# 1. Vẽ biểu đồ Loss, Dice Score, IoU của CẢ TRAIN VÀ VAL (để kiểm tra overfitting)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
axes[0].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
axes[0].set_title("BCE + Dice Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, history["train_dice"], label="Train Dice", linewidth=2)
axes[1].plot(epochs, history["val_dice"], label="Val Dice", linewidth=2)
axes[1].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
axes[1].set_title("Dice Score")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Dice")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(epochs, history["train_iou"], label="Train IoU", linewidth=2)
axes[2].plot(epochs, history["val_iou"], label="Val IoU", linewidth=2)
axes[2].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
axes[2].set_title("IoU Score")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("IoU")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
curves_path = os.path.join(OUT_DIR, "learning_curves.png")
plt.savefig(curves_path, dpi=130)
plt.close()
print(f"Đã lưu biểu đồ học tập: {curves_path}")

# 2. So sánh trực quan trên tập TEST: Ảnh gốc | Mask thật | Mask dự đoán
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MiniUNet(in_ch=3, out_ch=1, base=32).to(device)
model_path = os.path.join(OUT_DIR, "best_model.pth")
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.eval()

X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

sample_indices = np.linspace(0, len(X_test) - 1, NUM_SAMPLES, dtype=int)
batch_imgs = torch.from_numpy(X_test[sample_indices]).permute(0, 3, 1, 2).float() / 255.0
batch_imgs = batch_imgs.to(device)

with torch.no_grad():
    logits = model(batch_imgs)
    preds = (torch.sigmoid(logits) > 0.5).squeeze(1).cpu().numpy().astype(np.uint8)

fig, axes = plt.subplots(NUM_SAMPLES, 3, figsize=(10, 3.2 * NUM_SAMPLES))
for row, idx in enumerate(sample_indices):
    gt = y_test[idx]
    pr = preds[row]
    inter = (gt * pr).sum()
    dice = (2.0 * inter + 1e-6) / (gt.sum() + pr.sum() + 1e-6)

    axes[row, 0].imshow(X_test[idx])
    axes[row, 0].set_title(f"Ảnh Test #{idx} (RGB)")
    axes[row, 0].axis("off")

    axes[row, 1].imshow(gt, cmap="gray")
    axes[row, 1].set_title("Mask thật (Ground Truth)")
    axes[row, 1].axis("off")

    axes[row, 2].imshow(pr, cmap="gray")
    axes[row, 2].set_title(f"Mask dự đoán (Dice: {dice:.3f})")
    axes[row, 2].axis("off")

plt.tight_layout()
preds_path = os.path.join(OUT_DIR, "predictions.png")
plt.savefig(preds_path, dpi=130)
plt.close()
print(f"Đã lưu ảnh so sánh dự đoán: {preds_path}")

print("\n=== TÓM TẮT TỪ summary.json ===")
print(f"Epoch tốt nhất : {summary['best_epoch']} (Val Dice: {summary['best_val_dice']:.4f})")
print(f"Test Loss      : {summary['test_loss']:.4f}")
print(f"Test Dice      : {summary['test_dice']:.4f}")
print(f"Test IoU       : {summary['test_iou']:.4f}")