import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub
from torch.ao.nn.quantized import FloatFunctional


class ConvBNReLU(nn.Sequential):
    """Fuses cleanly into a single INT8 Conv2d + ReLU for Verilog export."""
    def __init__(self, in_ch, out_ch, k=3, pad=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=1, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class FPGAPlateNet(nn.Module):
    def __init__(self, num_anchors=2):
        super().__init__()
        self.quant = QuantStub()
        self.dequant_p3 = DeQuantStub()
        self.dequant_p4 = DeQuantStub()
        self.cat = FloatFunctional()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Backbone (Input: 3 x 160 x 224)
        self.s1 = ConvBNReLU(3, 16, k=3, pad=1)       # -> pool -> 16 x 80 x 112
        self.s2 = ConvBNReLU(16, 32, k=3, pad=1)      # -> pool -> 32 x 40 x 56

        self.s3a = ConvBNReLU(32, 64, k=3, pad=1)
        self.s3b = ConvBNReLU(64, 64, k=3, pad=1)     # -> pool -> P3: 64 x 20 x 28

        self.s4a = ConvBNReLU(64, 96, k=3, pad=1)
        self.s4b = ConvBNReLU(96, 96, k=3, pad=1)     # -> pool -> 96 x 10 x 14
        self.s4c = ConvBNReLU(96, 128, k=3, pad=1)    # -> P4: 128 x 10 x 14

        # Hardware-friendly FPN Neck (2x nearest-neighbor upsample = drop address LSB in Verilog)
        self.neck_reduce = ConvBNReLU(128, 32, k=1, pad=0)  # 32 x 10 x 14
        self.neck_fuse   = ConvBNReLU(64 + 32, 64, k=3, pad=1)  # 64 x 20 x 28

        # Raw linear detection heads: [obj, dx, dy, dw, dh] * num_anchors
        out_ch = num_anchors * 5
        self.head_p4 = nn.Conv2d(128, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.head_p3 = nn.Conv2d(64,  out_ch, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        x = self.quant(x)

        x = self.pool(self.s1(x))
        x = self.pool(self.s2(x))

        p3 = self.pool(self.s3b(self.s3a(x)))
        p4 = self.s4c(self.pool(self.s4b(self.s4a(p3))))

        p4_up = F.interpolate(self.neck_reduce(p4), scale_factor=2, mode="nearest")
        p3_fused = self.neck_fuse(self.cat.cat([p3, p4_up], dim=1))

        out_p4 = self.dequant_p4(self.head_p4(p4))        # [B, 10, 10, 14] (close/med)
        out_p3 = self.dequant_p3(self.head_p3(p3_fused))  # [B, 10, 20, 28] (far)
        return out_p3, out_p4

    def fuse_for_qat(self):
        """Call in train() mode right before torch.ao.quantization.prepare_qat()."""
        for m in self.modules():
            if isinstance(m, ConvBNReLU):
                torch.ao.quantization.fuse_modules_qat(m, ["0", "1", "2"], inplace=True)


if __name__ == "__main__":
    net = FPGAPlateNet()
    params = sum(p.numel() for p in net.parameters())
    y3, y4 = net(torch.randn(1, 3, 160, 224))
    print(f"Params: {params:,} ({params/1024:.1f} KB INT8) | P3: {tuple(y3.shape)} | P4: {tuple(y4.shape)}")