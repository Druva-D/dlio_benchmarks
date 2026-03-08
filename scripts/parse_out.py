import argparse
import re
from statistics import mean


def parse_out(path: str) -> None:
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()

    loads = [float(m) for m in re.findall(r"samples in ([0-9.]+) s", text)]
    compute_match = re.search(r"Computation time per step \(second\): ([0-9.]+)", text)
    compute = float(compute_match.group(1)) if compute_match else None

    avg_load = mean(loads) if loads else None
    max_load = max(loads) if loads else None

    print(f"loads_avg={avg_load}")
    print(f"loads_max={max_load}")
    print(f"compute={compute}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse DLIO out.txt metrics.")
    parser.add_argument("path", nargs="?", default="out.txt", help="Path to out.txt")
    args = parser.parse_args()
    parse_out(args.path)


if __name__ == "__main__":
    main()
