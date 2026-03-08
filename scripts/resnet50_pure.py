"""
Pure PyTorch ResNet50 training with torch.profiler.
No DLIO or dftracer dependencies.

Usage:
    python resnet50_pure.py
"""

import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity, schedule


# ── ResNet50 Bottleneck Block ────────────────────────────────────────────────

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 1,
                               bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ── ResNet50 ─────────────────────────────────────────────────────────────────

class ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.in_channels = 64

        # Stem
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        # Residual layers: [3, 4, 6, 3] blocks
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

        # Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * Bottleneck.expansion,
                          1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * Bottleneck.expansion),
            )

        layers = [Bottleneck(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ── Training loop ────────────────────────────────────────────────────────────

def train_step(model, optimizer, loss_fn, x, target):
    optimizer.zero_grad()
    pred = model(x)
    loss = loss_fn(pred, target)
    loss.backward()
    optimizer.step()
    return loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Match DLIO config: batch_size=200, input ~387x387, 3 channels
    # Using batch_size=50 (200/BATCH_SIZE_FACTOR=4) as in torch_layer.py
    batch_size = 50
    img_size = 387
    num_classes = 1000
    num_steps = 20

    model = ResNet50(num_classes=num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                                weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {batch_size}, Image: {img_size}x{img_size}")
    print(f"Steps: {num_steps}\n")

    # ── Profiled run ─────────────────────────────────────────────────────
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)

    # Warmup 2 steps, active profiling for the rest
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
        with_flops=True,
        with_modules=True,
        schedule=schedule(wait=0, warmup=2, active=num_steps - 2, repeat=1),
    ) as prof:
        for step in range(num_steps):
            x = torch.randn(batch_size, 3, img_size, img_size, device=device)
            target = torch.randint(0, num_classes, (batch_size,), device=device)

            loss = train_step(model, optimizer, loss_fn, x, target)

            prof.step()

            if (step + 1) % 5 == 0 or step == 0:
                print(f"  Step {step + 1:>3}: loss={loss.item():.4f}")

    # ── Print profiler summary ───────────────────────────────────────────
    print("\n" + "=" * 90)
    print("TOP 20 OPERATIONS BY TOTAL CPU TIME")
    print("=" * 90)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))

    if device == "cuda":
        print("\n" + "=" * 90)
        print("TOP 20 OPERATIONS BY TOTAL CUDA TIME")
        print("=" * 90)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))

        print("\n" + "=" * 90)
        print("TOP 10 OPERATIONS BY GPU MEMORY")
        print("=" * 90)
        print(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10))

    # ── Backward / autograd breakdown ────────────────────────────────────
    print("\n" + "=" * 90)
    print("BACKWARD / AUTOGRAD EVENTS")
    print("=" * 90)
    bwd_events = [e for e in prof.key_averages()
                  if "backward" in e.key.lower() or "autograd" in e.key.lower()]
    bwd_events.sort(key=lambda e: e.cpu_time_total, reverse=True)

    header = f"{'Event':<65} {'CPU Total':>12} {'CUDA Total':>12} {'Calls':>6}"
    print(header)
    print("-" * len(header))
    for e in bwd_events[:30]:
        cuda_t = getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0))
        print(f"{e.key[:64]:<65} {e.cpu_time_total:>10}us {cuda_t:>10}us {e.count:>6}")

    # ── FLOPs summary ────────────────────────────────────────────────────
    flops_events = [e for e in prof.key_averages() if e.flops > 0]
    if flops_events:
        total_flops = sum(e.flops for e in flops_events)
        print(f"\n{'=' * 90}")
        print(f"FLOPS SUMMARY")
        print(f"{'=' * 90}")
        print(f"Total FLOPs per step: {total_flops / (num_steps - 2):,.0f}")
        print(f"Total GFLOPs per step: {total_flops / (num_steps - 2) / 1e9:.2f}")
        flops_events.sort(key=lambda e: e.flops, reverse=True)
        print(f"\n{'Op':<55} {'FLOPs':>15} {'GFLOPs':>10}")
        print("-" * 82)
        for e in flops_events[:15]:
            print(f"{e.key[:54]:<55} {e.flops:>15,} {e.flops/1e9:>10.2f}")

    prof.export_chrome_trace("resnet50_pure.json")
    print(f"\nChrome trace saved to: resnet50_pure.json (open in Perfetto)")


if __name__ == "__main__":
    main()
