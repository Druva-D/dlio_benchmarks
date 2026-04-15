"""
Pure PyTorch ResNet50 training with dftracer instrumentation.
No DLIO dependencies. Loads real JPEG data from disk via a PyTorch DataLoader.

Matches DLIO's resnet.py compute behavior exactly:
  - Reader produces (max_dimension, max_dimension) uint8 arrays per sample
    where max_dimension = int(sqrt(record_length_bytes_resize))
  - validate_data: (B, H, W) -> unsqueeze(1).repeat(1,3,1,1) -> (B, 3, H, W)
  - BATCH_SIZE_FACTOR=4 slices batch from 200 -> 50
  - SGD(lr=1, momentum=1, weight_decay=1)
  - CrossEntropyLoss with zeros((B, 1000)) target
  - MaxPool2d(3, stride=2) without padding

Usage:
    bash scripts/run_resnet50_pure.sh
    python scripts/resnet50_pure.py --data-dir /path/to/data/train [--num-steps N]
"""

import argparse
import math
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from dftracer.python.ai_common import dftracer


BATCH_SIZE_FACTOR = 4


# -- Dataset -----------------------------------------------------------------

class DLIOStyleDataset(Dataset):
    """Mimics DLIO's pytorch reader: reads JPEG files from disk, but returns
    a fixed-size (max_dimension, max_dimension) uint8 array per sample.

    DLIO's reader calls open/read/preprocess on the file (triggering real I/O),
    then returns resized_image which is a pre-allocated random array.  We do
    the same: read the file to generate real I/O traffic, then return a
    random array of the correct shape.
    """

    def __init__(self, data_dir, max_dimension, max_files=None):
        self.data_dir = data_dir
        self.max_dimension = max_dimension
        self.files = sorted(
            f for f in os.listdir(data_dir)
            if f.lower().endswith((".jpeg", ".jpg"))
        )
        if max_files is not None:
            self.files = self.files[:max_files]
        # Pre-allocated resized_image, same as DLIO's config.resized_image
        self._resized_image = np.random.randint(
            255, size=(max_dimension, max_dimension), dtype=np.uint8)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.data_dir, self.files[idx])
        # Read the file to generate real disk I/O (matching DLIO's reader)
        with open(path, "rb") as f:
            _ = f.read()
        # Return the fixed resized_image (same as DLIO's resize())
        return torch.from_numpy(self._resized_image.copy())


# -- ResNet50 Bottleneck Block -----------------------------------------------
# Matches DLIO's ResNet50Block in resnet.py exactly.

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
# MaxPool2d without padding, matching DLIO's max_pool2d(3, stride=2).

class ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2)  # No padding, matching DLIO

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


# -- validate_data (matches DLIO resnet.py) ----------------------------------

def validate_data(data, num_classes=1000):
    """Reshape data exactly like DLIO's ResNet50.validate_data.

    Input:  (B, H, W) uint8 tensor from the reader
    Output: input_data (B, 3, H, W) float, target (B, num_classes) zeros
    """
    if len(data.shape) == 3:
        # (B, H, W) -> (B, 3, H, W) — duplicate single channel to 3
        data = data.unsqueeze(1).repeat(1, 3, 1, 1)
    elif len(data.shape) == 2:
        data = data.unsqueeze(1).unsqueeze(2).repeat(1, 3, 1, 1)
    input_data = data.float()
    target = torch.zeros((input_data.shape[0], num_classes))
    return input_data, target


# -- transform (matches DLIO torch_layer.py) ---------------------------------

def transform(input_data, target, device):
    """Slice batch by BATCH_SIZE_FACTOR and move to device."""
    if BATCH_SIZE_FACTOR > 1:
        samples = input_data.shape[0] // BATCH_SIZE_FACTOR
        if samples > 0:
            input_data = input_data[:samples]
            target = target[:samples]
    return input_data.to(device), target.to(device)


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pure ResNet50 training benchmark")
    parser.add_argument("--data-dir",
                        default="/home/dlio/dlio_shared/dlio_benchmark/new_data/resnet40/train",
                        help="Path to training JPEG directory")
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=200,
                        help="Batch size before BATCH_SIZE_FACTOR (default: 200)")
    parser.add_argument("--record-length-resize", type=int, default=150528,
                        help="record_length_bytes_resize from DLIO config (default: 150528)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader worker processes (default: 4)")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Max files to use from data dir (default: all)")
    parser.add_argument("--trace-name", default="resnet50_pure",
                        help="Output pfw filename prefix (default: resnet50_pure)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if not os.path.isdir(args.data_dir):
        print(f"Error: data directory not found: {args.data_dir}")
        print("Generate data first: bash scripts/generate_data.sh resnet_pt")
        return

    max_dimension = int(math.sqrt(args.record_length_resize))
    effective_batch = args.batch_size // BATCH_SIZE_FACTOR

    # -- DataLoader -----------------------------------------------------------
    dataset = DLIOStyleDataset(args.data_dir, max_dimension,
                               max_files=args.max_files)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,  # DLIO uses pin_memory: false
        drop_last=True,
    )

    num_classes = 1000
    num_steps = args.num_steps

    model = ResNet50(num_classes=num_classes).to(device)
    # Match DLIO: SGD(lr=1, momentum=1, weight_decay=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1, momentum=1,
                                weight_decay=1)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Dataset: {len(dataset)} files from {args.data_dir}")
    print(f"Batch size: {args.batch_size} -> {effective_batch} (BATCH_SIZE_FACTOR={BATCH_SIZE_FACTOR})")
    print(f"Input shape: ({effective_batch}, 3, {max_dimension}, {max_dimension})")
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
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        # validate_data: (B, H, W) -> (B, 3, H, W) + zeros target
        x, target = validate_data(batch, num_classes)
        # transform: slice by BATCH_SIZE_FACTOR, move to device
        x, target = transform(x, target, device)

        if device == "cuda":
            torch.cuda.synchronize()
        td1 = dft.get_time()
        dft.log_event("data_loading", "ResNet50", int(td0), int(td1 - td0),
                      {"step": (0, step)}, {}, {})

        # compute (matches DLIO's PyTorchLayers.compute)
        # Sync before each timing point so dft.get_time() captures real GPU
        # execution time, not just kernel launch overhead.  The syncs sit
        # inside the compute section where the GPU is the bottleneck and the
        # CPU is idle anyway, so they don't reduce throughput — data-loading
        # still overlaps with GPU work between steps.

        # forward (matches DLIO's forward_pass)
        if device == "cuda":
            torch.cuda.synchronize()
        tc0 = dft.get_time()
        t0 = tc0
        model.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, target)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = dft.get_time()
        dft.log_event("forward_pass", "ResNet50", int(t0), int(t1 - t0),
                      {"step": (0, step)}, {}, {})

        # backward (matches DLIO's backward_pass)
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
