"""
Pure PyTorch ResNet50 training with dftracer.
No dynamo compile — uses native torch.profiler per step and emits all events
as pfw via dft.log_event. Logs forward_pass, backward_pass, and compute.

Usage:
    bash run_resnet50_dftracer.sh
"""

import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity

from dftracer.python.ai_common import dftracer

_INT32_MAX = 2147483647
_INT32_MIN = -2147483648


def _clamp32(v):
    if v > _INT32_MAX:
        return _INT32_MAX
    if v < _INT32_MIN:
        return _INT32_MIN
    return v


def emit_profiler_events(prof, dft, base_time, cat="PP"):
    """Emit all pytorch profiler events into pfw via dft.log_event."""
    try:
        events = prof.events()
    except Exception:
        return 0

    count = 0
    dft.enter_event()
    for event in events:
        time_range = getattr(event, "time_range", None)
        if time_range is None:
            continue
        elapsed = getattr(time_range, "elapsed_us", 0)
        if callable(elapsed):
            elapsed = elapsed()
        duration = int(elapsed or 0)
        if duration <= 0:
            continue
        start_val = getattr(time_range, "start", 0)
        if callable(start_val):
            start_val = start_val()
        start = base_time + int(start_val or 0)
        name = getattr(event, "key", None) or getattr(event, "name", "event")

        int_args = {}
        device_time = int(getattr(event, "device_time_total",
                      getattr(event, "cuda_time_total", 0)) or 0)
        if device_time:
            int_args["device_time_us"] = (0, _clamp32(device_time))
        self_cpu = int(getattr(event, "self_cpu_time_total", 0) or 0)
        if self_cpu:
            int_args["self_cpu_time_us"] = (0, _clamp32(self_cpu))

        for attr, key in [
            ("cpu_memory_usage", "cpu_mem_kb"),
            ("device_memory_usage", "device_mem_kb"),
            ("self_cpu_memory_usage", "self_cpu_mem_kb"),
            ("self_device_memory_usage", "self_device_mem_kb"),
        ]:
            val = int(getattr(event, attr, 0) or 0)
            if val:
                int_args[key] = (0, _clamp32(val // 1024))

        flops = int(getattr(event, "flops", 0) or 0)
        if flops:
            int_args["mflops"] = (0, _clamp32(flops // 1_000_000))

        string_args = {}
        input_shapes = getattr(event, "input_shapes", None)
        if input_shapes:
            string_args["input_shapes"] = (0, str(input_shapes))

        dft.log_event(str(name), cat, start, duration,
                      int_args, {}, string_args)
        count += 1
    dft.exit_event()
    return count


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


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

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

    # ── dftracer init ────────────────────────────────────────────────────
    df_logger = dftracer.initialize_log("resnet50_dftracer.pfw")
    dft = dftracer.get_instance()

    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)

    total_pp = 0

    for step in range(num_steps):
        x = torch.randn(batch_size, 3, img_size, img_size, device=device)
        target = torch.randint(0, num_classes, (batch_size,), device=device)

        # ── compute event ────────────────────────────────────────────
        tc0 = dft.get_time()

        with profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_flops=True,
            with_modules=True,
        ) as prof:
            base_time = dft.get_time()

            # forward_pass
            t0 = dft.get_time()
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, target)
            t1 = dft.get_time()
            dft.log_event("forward_pass", "ResNet50", int(t0), int(t1 - t0))

            # backward_pass
            t2 = dft.get_time()
            loss.backward()
            optimizer.step()
            t3 = dft.get_time()
            dft.log_event("backward_pass", "ResNet50", int(t2), int(t3 - t2))

        tc1 = dft.get_time()
        dft.log_event("compute", "ResNet50", int(tc0), int(tc1 - tc0))

        # Emit all pytorch profiler events to pfw
        n = emit_profiler_events(prof, dft, base_time)
        total_pp += n

        if (step + 1) % 5 == 0 or step == 0:
            print(f"  Step {step + 1:>3}: loss={loss.item():.4f}  (PP events: {n})")

    df_logger.finalize()

    print(f"\nTotal PP events emitted: {total_pp}")
    print(f"Custom events: {num_steps} compute + {num_steps} forward_pass + {num_steps} backward_pass")

    # ── Summarize the pfw trace ──────────────────────────────────────────
    import json, glob

    trace_file = None
    for pattern in ["resnet50_dftracer*.pfw", "resnet50_dftracer*.pfw.gz"]:
        matches = glob.glob(pattern)
        if matches:
            trace_file = sorted(matches)[-1]
            break

    if not trace_file:
        print("Trace file not found!")
        return 1

    print(f"Trace file: {trace_file}")

    events_by_cat = {}
    total = 0
    with open(trace_file, "r") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line or line in ("[]", "[", "]"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            cat = ev.get("cat", "")
            name = ev.get("name", "")
            dur = ev.get("dur", 0)
            events_by_cat.setdefault(cat, []).append((name, dur))
            total += 1

    print(f"Total events: {total}")
    print(f"Categories: {sorted(events_by_cat.keys())}\n")

    for cat in sorted(events_by_cat.keys()):
        evts = events_by_cat[cat]
        names = {}
        for name, dur in evts:
            entry = names.setdefault(name, {"count": 0, "total_dur": 0})
            entry["count"] += 1
            entry["total_dur"] += dur

        print(f"{'=' * 95}")
        print(f"Category: {cat}  ({len(evts)} events, {len(names)} unique ops)")
        print(f"{'=' * 95}")
        sorted_names = sorted(names.items(), key=lambda x: x[1]["total_dur"], reverse=True)
        header = f"{'Event':<60} {'Count':>7} {'Total (us)':>14} {'Avg (us)':>12}"
        print(header)
        print("-" * len(header))
        for name, info in sorted_names[:25]:
            avg = info["total_dur"] / info["count"] if info["count"] else 0
            print(f"{name[:59]:<60} {info['count']:>7} {info['total_dur']:>14,} {avg:>12,.1f}")
        if len(sorted_names) > 25:
            print(f"  ... and {len(sorted_names) - 25} more ops")
        print()

    # forward/backward/compute breakdown
    print(f"{'=' * 95}")
    print("FORWARD / BACKWARD / COMPUTE BREAKDOWN")
    print(f"{'=' * 95}")
    for event_name in ["forward_pass", "backward_pass", "compute"]:
        matching = [(n, d) for cat_evts in events_by_cat.values()
                    for n, d in cat_evts if n == event_name]
        if matching:
            durs = [d for _, d in matching]
            print(f"\n{event_name}:")
            print(f"  Count: {len(durs)}")
            print(f"  Total: {sum(durs):,} us ({sum(durs)/1e6:.3f} s)")
            print(f"  Avg:   {sum(durs)/len(durs):,.1f} us ({sum(durs)/len(durs)/1e6:.4f} s)")
            print(f"  Min:   {min(durs):,} us  |  Max: {max(durs):,} us")

    # backward/autograd from PP
    pp_evts = events_by_cat.get("PP", [])
    if pp_evts:
        bwd = {}
        for name, dur in pp_evts:
            if "backward" in name.lower() or "autograd" in name.lower():
                entry = bwd.setdefault(name, {"count": 0, "total_dur": 0})
                entry["count"] += 1
                entry["total_dur"] += dur
        if bwd:
            print(f"\n{'=' * 95}")
            print(f"BACKWARD / AUTOGRAD EVENTS (from PP category)")
            print(f"{'=' * 95}")
            sorted_bwd = sorted(bwd.items(), key=lambda x: x[1]["total_dur"], reverse=True)
            header = f"{'Event':<60} {'Count':>7} {'Total (us)':>14} {'Avg (us)':>12}"
            print(header)
            print("-" * len(header))
            for name, info in sorted_bwd[:30]:
                avg = info["total_dur"] / info["count"] if info["count"] else 0
                print(f"{name[:59]:<60} {info['count']:>7} {info['total_dur']:>14,} {avg:>12,.1f}")


if __name__ == "__main__":
    main()
