"""Single-rank DLIO launcher: initialize CUPTI before model construction."""
import os
from pathlib import Path
from dftracer.python import dftracer

def main():
    root = Path(os.environ['RUN_ROOT'])
    trace = dftracer.initialize_log(
        logfile=str(root / 'run' / 'trace-0-of-1.pfw'),
        data_dir=str(root / 'data'),
        process_id=0,
    )
    try:
        from dlio_benchmark import main as benchmark
        benchmark.set_dftracer_initialize(False)
        benchmark.set_dftracer_finalize(False)
        benchmark.main()
    finally:
        trace.finalize()


if __name__ == "__main__":
    main()
