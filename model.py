import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Khối cơ bản của U-Net: 2 lần (Conv2d 3x3 -> BatchNorm -> ReLU)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MiniUNet(nn.Module):
    """Kiến trúc chữ U gọn nhẹ cho ảnh RGB 3 kênh (256x256) -> Mask 1 kênh logits."""
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder: thu nhỏ dần kích thước ảnh để hiểu ngữ cảnh
        self.enc1 = DoubleConv(in_ch, base)           # 256x256, 32 kênh
        self.enc2 = DoubleConv(base, base * 2)        # 128x128, 64 kênh
        self.enc3 = DoubleConv(base * 2, base * 4)    # 64x64,   128 kênh

        # Bottleneck: đáy chữ U (đặc trưng sâu nhất, ảnh nhỏ nhất)
        self.bottleneck = DoubleConv(base * 4, base * 8)  # 32x32, 256 kênh

        # Decoder: phóng to ngược lại + nối tắt (Skip Connection) từ Encoder
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)    # ghép (u3 + e3) -> 128+128 = 256 kênh

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)    # ghép (u2 + e2) -> 64+64 = 128 kênh

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)        # ghép (u1 + e1) -> 32+32 = 64 kênh

        # Lớp đầu ra 1x1: trả về logits thô (chưa qua Sigmoid để tính BCEWithLogitsLoss ổn định)
        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x, verbose=False):
        if verbose:
            print(f"Input     : {tuple(x.shape)}")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        if verbose:
            print(f"Encoder 1 : {tuple(e1.shape)}")
            print(f"Encoder 2 : {tuple(e2.shape)}")
            print(f"Encoder 3 : {tuple(e3.shape)}")
            print(f"Bottleneck: {tuple(b.shape)}")

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))   # Skip connection tầng 3
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # Skip connection tầng 2
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # Skip connection tầng 1
        out = self.head(d1)

        if verbose:
            print(f"Decoder 3 : {tuple(d3.shape)}")
            print(f"Decoder 2 : {tuple(d2.shape)}")
            print(f"Decoder 1 : {tuple(d1.shape)}")
            print(f"Output    : {tuple(out.shape)}")

        return out


if __name__ == "__main__":
    model = MiniUNet(in_ch=3, out_ch=1, base=32)
    dummy = torch.randn(2, 3, 256, 256)
    print("=== Kiểm tra luồng kích thước (Batch, Kênh, Cao, Rộng) ===")
    _ = model(dummy, verbose=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTổng số tham số học được: {n_params:,}")