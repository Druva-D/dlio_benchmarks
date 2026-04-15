"""
Pure PyTorch UNet3D training with dftracer instrumentation.
No DLIO dependencies. Matches DLIO's unet3d.py architecture exactly:
  - Filters: [32, 64, 128, 256, 320]
  - InstanceNorm3d (not BatchNorm3d)
  - Downsampling via strided Conv3d (not MaxPool3d)
  - Separate bottleneck block
  - Each conv block: Conv3d + InstanceNorm3d + ReLU
  - Optimizer: Adam(lr=1e-4)
  - ConvTranspose3d for upsampling with skip connection padding

Usage:
    bash scripts/run_unet3d_pure.sh
    python scripts/unet3d_pure.py [--num-steps N] [--batch-size B] [--vol-size S]
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from dftracer.python.ai_common import dftracer


# -- UNet3D Building Blocks (matching DLIO's unet3d.py) ----------------------

class ConvBlock3D(nn.Module):
    """Conv3d + InstanceNorm3d + ReLU (matches DLIO's ConvBlock3D)."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm = nn.InstanceNorm3d(out_ch, affine=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))


class InputBlock(nn.Module):
    """Two ConvBlock3D (matches DLIO's InputBlock)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBlock3D(in_ch, out_ch)
        self.conv2 = ConvBlock3D(out_ch, out_ch)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class DownsampleBlock(nn.Module):
    """Strided ConvBlock3D + ConvBlock3D (matches DLIO's DownsampleBlock)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBlock3D(in_ch, out_ch, stride=2)
        self.conv2 = ConvBlock3D(out_ch, out_ch)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class UpsampleBlock(nn.Module):
    """ConvTranspose3d + concat skip + two ConvBlock3D (matches DLIO's UpsampleBlock)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, padding=0)
        self.conv1 = ConvBlock3D(2 * out_ch, out_ch)
        self.conv2 = ConvBlock3D(out_ch, out_ch)

    def forward(self, x, skip):
        x = self.upsample(x)
        # Handle size mismatches (matching DLIO's pad/crop logic)
        if x.shape[2:] != skip.shape[2:]:
            target = [max(a, b) for a, b in zip(x.shape[2:], skip.shape[2:])]
            if any(x.shape[i+2] < target[i] for i in range(3)):
                pad = []
                for i in reversed(range(3)):
                    pad.extend([0, target[i] - x.shape[i+2]])
                x = F.pad(x, pad)
            x = x[:, :, :target[0], :target[1], :target[2]]
            if any(skip.shape[i+2] < target[i] for i in range(3)):
                pad = []
                for i in reversed(range(3)):
                    pad.extend([0, target[i] - skip.shape[i+2]])
                skip = F.pad(skip, pad)
            skip = skip[:, :, :target[0], :target[1], :target[2]]
        x = torch.cat((x, skip), dim=1)
        return self.conv2(self.conv1(x))


# -- UNet3D (matching DLIO's architecture) -----------------------------------

class UNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=3):
        super().__init__()
        filters = [32, 64, 128, 256, 320]

        self.input_block = InputBlock(in_channels, filters[0])

        self.down_blocks = nn.ModuleList()
        for i in range(len(filters) - 1):
            self.down_blocks.append(DownsampleBlock(filters[i], filters[i+1]))

        self.bottleneck = InputBlock(filters[-1], filters[-1])

        self.up_blocks = nn.ModuleList()
        for i in range(len(filters) - 1, 0, -1):
            self.up_blocks.append(UpsampleBlock(filters[i], filters[i-1]))

        self.output_layer = nn.Conv3d(filters[0], num_classes, 1, bias=True)

    def forward(self, x):
        x = self.input_block(x)

        skips = []
        for down in self.down_blocks:
            skips.append(x)
            x = down(x)

        x = self.bottleneck(x)

        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = up(x, skip)

        return self.output_layer(x)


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
    # Match DLIO: Adam(lr=1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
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

        # Sync before each timing point so dft.get_time() captures real GPU
        # execution time, not just kernel launch overhead.  The syncs sit
        # inside the compute section where the GPU is the bottleneck and the
        # CPU is idle anyway, so they don't reduce throughput — data-loading
        # still overlaps with GPU work between steps.

        # forward
        if device == "cuda":
            torch.cuda.synchronize()
        tc0 = dft.get_time()
        t0 = tc0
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
