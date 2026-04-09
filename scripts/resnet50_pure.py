"""
Pure PyTorch ResNet50 training with dftracer instrumentation.
No DLIO dependencies. Loads real JPEG data from disk using a PyTorch DataLoader,
matching the same dataset used by the DLIO configs (e.g. resnet_h100.yaml).

Logs data_loading, forward_pass, backward_pass, and compute events per step.

Usage:
    bash scripts/run_resnet50_pure.sh
    python scripts/resnet50_pure.py --data-dir /path/to/data/train [--num-steps N]
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from dftracer.python.ai_common import dftracer


# -- Dataset -----------------------------------------------------------------

class JPEGDataset(Dataset):
    """Loads JPEG images from a flat directory."""

    def __init__(self, data_dir, transform=None, max_files=None):
        self.data_dir = data_dir
        self.transform = transform
        self.files = sorted(
            f for f in os.listdir(data_dir)
            if f.lower().endswith((".jpeg", ".jpg"))
        )
        if max_files is not None:
            self.files = self.files[:max_files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.data_dir, self.files[idx])
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        # Synthetic label (we only care about I/O + compute timing)
        label = idx % 1000
        return img, label


# -- ResNet50 Bottleneck Block -----------------------------------------------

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


# -- ResNet50 ----------------------------------------------------------------

class ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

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


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pure ResNet50 training benchmark")
    parser.add_argument("--data-dir",
                        default="/home/dlio/dlio_shared/dlio_benchmark/new_data/resnet40/train",
                        help="Path to training JPEG directory")
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Batch size (default: 50; DLIO config uses 200 but split across workers)")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Resize images to this size (default: 224)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader worker processes (default: 4)")
    parser.add_argument("--trace-name", default="resnet50_pure",
                        help="Output pfw filename prefix (default: resnet50_pure)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if not os.path.isdir(args.data_dir):
        print(f"Error: data directory not found: {args.data_dir}")
        print("Generate data first: bash scripts/generate_data.sh resnet_h100")
        return

    # -- DataLoader -----------------------------------------------------------
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    dataset = JPEGDataset(args.data_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    batch_size = args.batch_size
    img_size = args.img_size
    num_classes = 1000
    num_steps = args.num_steps

    model = ResNet50(num_classes=num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                                weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Dataset: {len(dataset)} images from {args.data_dir}")
    print(f"Batch size: {batch_size}, Image: {img_size}x{img_size}, Workers: {args.num_workers}")
    print(f"Steps: {num_steps}\n")

    # -- dftracer init --------------------------------------------------------
    df_logger = dftracer.initialize_log(f"{args.trace_name}.pfw")
    dft = dftracer.get_instance()

    data_iter = iter(dataloader)
    for step in range(num_steps):
        # data loading
        if device == "cuda":
            torch.cuda.synchronize()
        td0 = dft.get_time()

        try:
            x, target = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x, target = next(data_iter)

        x = x.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if device == "cuda":
            torch.cuda.synchronize()
        td1 = dft.get_time()
        dft.log_event("data_loading", "ResNet50", int(td0), int(td1 - td0),
                      {"step": (0, step)}, {}, {})

        # compute
        tc0 = dft.get_time()

        # forward
        t0 = dft.get_time()
        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, target)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = dft.get_time()
        dft.log_event("forward_pass", "ResNet50", int(t0), int(t1 - t0),
                      {"step": (0, step)}, {}, {})

        # backward
        t2 = dft.get_time()
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t3 = dft.get_time()
        dft.log_event("backward_pass", "ResNet50", int(t2), int(t3 - t2),
                      {"step": (0, step)}, {}, {})

        tc1 = dft.get_time()
        dft.log_event("compute", "ResNet50", int(tc0), int(tc1 - tc0),
                      {"step": (0, step)}, {}, {})

        if (step + 1) % 5 == 0 or step == 0:
            print(f"  Step {step + 1:>3}: loss={loss.item():.4f}")

    df_logger.finalize()
    print(f"\nDone. Trace written to {args.trace_name}*.pfw")


if __name__ == "__main__":
    main()
