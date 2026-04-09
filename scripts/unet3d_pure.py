"""
Pure PyTorch UNet3D training with dftracer instrumentation.
No DLIO dependencies. Logs forward_pass, backward_pass, and compute events.

Usage:
    bash scripts/run_unet3d_pure.sh
    # or directly (with dftracer env vars set):
    python scripts/unet3d_pure.py [--num-steps N] [--batch-size B] [--vol-size S]
"""

import argparse

import torch
import torch.nn as nn

from dftracer.python.ai_common import dftracer


# -- UNet3D Building Blocks --------------------------------------------------

class DoubleConv3d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv3d(in_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv3d(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# -- UNet3D ------------------------------------------------------------------

class UNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, base_features=32):
        super().__init__()
        f = base_features

        self.inc = DoubleConv3d(in_channels, f)
        self.down1 = Down(f, f * 2)
        self.down2 = Down(f * 2, f * 4)
        self.down3 = Down(f * 4, f * 8)
        self.down4 = Down(f * 8, f * 16)

        self.up1 = Up(f * 16, f * 8)
        self.up2 = Up(f * 8, f * 4)
        self.up3 = Up(f * 4, f * 2)
        self.up4 = Up(f * 2, f)

        self.outc = nn.Conv3d(f, num_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pure UNet3D training benchmark")
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Batch size (default: 2, matches DLIO config)")
    parser.add_argument("--vol-size", type=int, default=128)
    parser.add_argument("--trace-name", default="unet3d_pure",
                        help="Output pfw filename prefix (default: unet3d_pure)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    batch_size = args.batch_size
    in_channels = 1
    vol_size = args.vol_size
    num_classes = 3
    num_steps = args.num_steps

    model = UNet3D(in_channels=in_channels, num_classes=num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                                weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {batch_size}, Volume: {vol_size}^3, Channels: {in_channels}")
    print(f"Steps: {num_steps}\n")

    # -- dftracer init --------------------------------------------------------
    df_logger = dftracer.initialize_log(f"{args.trace_name}.pfw")
    dft = dftracer.get_instance()

    for step in range(num_steps):
        x = torch.randn(batch_size, in_channels, vol_size, vol_size, vol_size,
                        device=device)
        target = torch.randint(0, num_classes,
                               (batch_size, vol_size, vol_size, vol_size),
                               device=device)

        if device == "cuda":
            torch.cuda.synchronize()

        tc0 = dft.get_time()

        # forward
        t0 = dft.get_time()
        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, target)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = dft.get_time()
        dft.log_event("forward_pass", "UNet3D", int(t0), int(t1 - t0),
                      {"step": (0, step)}, {}, {})

        # backward
        t2 = dft.get_time()
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t3 = dft.get_time()
        dft.log_event("backward_pass", "UNet3D", int(t2), int(t3 - t2),
                      {"step": (0, step)}, {}, {})

        tc1 = dft.get_time()
        dft.log_event("compute", "UNet3D", int(tc0), int(tc1 - tc0),
                      {"step": (0, step)}, {}, {})

        if (step + 1) % 5 == 0 or step == 0:
            print(f"  Step {step + 1:>3}: loss={loss.item():.4f}")

    df_logger.finalize()
    print(f"\nDone. Trace written to {args.trace_name}*.pfw")


if __name__ == "__main__":
    main()
