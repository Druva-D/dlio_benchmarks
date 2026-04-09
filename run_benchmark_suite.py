#!/usr/bin/env python3
"""
DLIO Benchmark Suite Runner

Runs the DLIO benchmark with multiple data loaders (pytorch, load_mem, synthetic),
renames output directories, and runs the analysis pipeline.

Supports two execution modes:
  - Local (default): runs scripts/run_droid.sh directly
  - Slurm (--slurm):  submits scripts/dlio_job.sbatch via sbatch and waits

Usage:
    python run_benchmark_suite.py <run_name> [--config CONFIG] [--nocompute] [--slurm]
    python run_benchmark_suite.py my_run
    python run_benchmark_suite.py my_run --config unet3d_pt
    python run_benchmark_suite.py my_run --nocompute --slurm
    python run_benchmark_suite.py my_run --config unet3d_pt --slurm --partition=gpu --nodes=2 --gpus-per-node=4
"""

import os
import subprocess
import re
import time
import sys
import argparse
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SHARED_DIR = os.path.dirname(SCRIPT_DIR)

DLIO_DIR = os.path.join(SHARED_DIR, "dlio_benchmark")
ANALYSIS_DIR = os.path.join(SCRIPT_DIR, "analysis")
RUNNER_SCRIPT = os.path.join(SCRIPT_DIR, "scripts", "run_droid.sh")
SBATCH_SCRIPT = os.path.join(SCRIPT_DIR, "scripts", "dlio_job.sbatch")
LOG_DIR = os.path.join(DLIO_DIR, "hydra_log")


def resolve_config_paths(workload):
    """Derive all config-dependent paths from the workload name (e.g. resnet_pt, unet3d_pt)."""
    config_path = os.path.join(SCRIPT_DIR, "configs", f"{workload}.yaml")
    dlio_config_path = os.path.join(DLIO_DIR, "dlio_benchmark", "configs", "workload", f"{workload}.yaml")

    # Read model name from config to determine hydra output dir
    with open(config_path, "r") as f:
        for line in f:
            m = re.match(r"^\s+name:\s+(\S+)", line)
            if m:
                model_name = m.group(1)
                break
        else:
            print(f"Error: Could not find model name in {config_path}")
            sys.exit(1)

    hydra_output_dir = os.path.join(DLIO_DIR, "hydra_log", model_name)
    return config_path, dlio_config_path, hydra_output_dir

LOADERS = ["pytorch", "load_mem", "synthetic"]
LOADER_LABELS = {
    "pytorch": "data",
    "load_mem": "loadmem",
    "synthetic": "synth",
}

# Per-batch sleep time (seconds) for synthetic and load_mem loaders.
# Calibrate with: python scripts/calibrate_sleep.py <pytorch_run_dir>
# Must be updated once per dataset/batch_size combination.
DLIO_SLEEP_TIME = 5

log_file_path = None


def log_output(message):
    print(message)
    if log_file_path:
        with open(log_file_path, "a") as f:
            f.write(message + "\n")


def update_config(loader, nocompute, config_path, dlio_config_path):
    log_output(f"Updating config to use {loader}...")
    with open(config_path, "r") as f:
        content = f.read()

    pattern = r"^(\s+data_loader:\s+)(\w+)"
    match = re.search(pattern, content, re.MULTILINE)

    if match:
        log_output(f"Found current loader: {match.group(2)}")
        content = re.sub(pattern, f"\\g<1>{loader}", content, count=1, flags=re.MULTILINE)
        log_output(f"Updated data_loader to: {loader}")
    else:
        log_output(f"Error: Could not find active data_loader in {config_path}")
        sys.exit(1)

    compute_val = "False" if nocompute else "True"
    content = re.sub(
        r"^(\s+communication:\s+)\S+",
        f"\\g<1>{compute_val}",
        content, count=1, flags=re.MULTILINE
    )
    content = re.sub(
        r"^(\s+compute:\s+)\S+",
        f"\\g<1>{compute_val}",
        content, count=1, flags=re.MULTILINE
    )

    with open(config_path, "w") as f:
        f.write(content)

    # Sync local config into dlio_benchmark so the runner picks it up
    shutil.copy2(config_path, dlio_config_path)
    log_output(f"Updated compute={compute_val}, communication={compute_val}")
    log_output(f"Synced config to {dlio_config_path}")


# ── Local execution ─────────────────────────────────────────────────────────

def run_benchmark_local():
    log_output(f"Running {RUNNER_SCRIPT}...")
    try:
        process = subprocess.Popen(
            [RUNNER_SCRIPT],
            cwd=DLIO_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        with open(log_file_path, "a") as f:
            for line in process.stdout:
                line = line.rstrip()
                print(line)
                f.write(line + "\n")

        process.wait()
        if process.returncode != 0:
            log_output(f"Error running benchmark: Return code {process.returncode}")
            sys.exit(1)

    except subprocess.CalledProcessError as e:
        log_output(f"Error running benchmark: {e}")
        sys.exit(1)


# ── Slurm execution ─────────────────────────────────────────────────────────

def submit_slurm_job(job_name, slurm_args, workload):
    """Submit an sbatch job and return the job ID."""
    slurm_log_dir = os.path.join(LOG_DIR, "slurm")
    os.makedirs(slurm_log_dir, exist_ok=True)

    cmd = [
        "sbatch",
        f"--job-name={job_name}",
        f"--output={os.path.join(slurm_log_dir, f'{job_name}_%j.out')}",
        f"--error={os.path.join(slurm_log_dir, f'{job_name}_%j.err')}",
        f"--chdir={DLIO_DIR}",
        "--parsable",
    ]

    # Add user-specified slurm overrides
    if slurm_args.get("partition"):
        cmd.append(f"--partition={slurm_args['partition']}")
    if slurm_args.get("nodes"):
        cmd.append(f"--nodes={slurm_args['nodes']}")
    if slurm_args.get("ntasks_per_node"):
        cmd.append(f"--ntasks-per-node={slurm_args['ntasks_per_node']}")
    if slurm_args.get("gpus_per_node"):
        cmd.append(f"--gpus-per-node={slurm_args['gpus_per_node']}")
    if slurm_args.get("time_limit"):
        cmd.append(f"--time={slurm_args['time_limit']}")
    if slurm_args.get("account"):
        cmd.append(f"--account={slurm_args['account']}")

    # Export workload env vars into the job
    cmd.append(f"--export=ALL,WORKLOAD={workload},GENERATE_DATA=False,TRAIN=True,EPOCHS=1")

    cmd.append(SBATCH_SCRIPT)

    log_output(f"Submitting: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        log_output(f"sbatch failed: {result.stderr.strip()}")
        sys.exit(1)

    job_id = result.stdout.strip().split(";")[0]  # parsable format may include cluster
    log_output(f"Submitted job {job_id}")
    return job_id


def wait_for_slurm_job(job_id, poll_interval=10):
    """Poll sacct/squeue until the job finishes. Returns True if COMPLETED."""
    log_output(f"Waiting for job {job_id}...")

    while True:
        # Check job state via sacct
        result = subprocess.run(
            ["sacct", "-j", job_id, "--format=State", "--noheader", "--parsable2"],
            capture_output=True, text=True
        )

        if result.returncode != 0:
            # sacct may not be available immediately, fall back to squeue
            sq = subprocess.run(
                ["squeue", "-j", job_id, "--noheader", "--format=%T"],
                capture_output=True, text=True
            )
            if sq.stdout.strip() == "":
                # Job no longer in queue — assume finished
                break
            state = sq.stdout.strip().split("\n")[0]
        else:
            # sacct returns one line per job step; take the first (main job)
            states = [s.strip() for s in result.stdout.strip().split("\n") if s.strip()]
            if not states:
                time.sleep(poll_interval)
                continue
            state = states[0]

        log_output(f"  Job {job_id}: {state}")

        if state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                      "PREEMPTED", "OUT_OF_MEMORY"):
            if state != "COMPLETED":
                log_output(f"Job {job_id} ended with state: {state}")
                return False
            return True

        time.sleep(poll_interval)

    return True


def run_benchmark_slurm(run_name, loader_idx, loader, slurm_args, workload):
    """Submit and wait for a single benchmark run via Slurm."""
    job_name = f"dlio_{run_name}_{loader}"
    job_id = submit_slurm_job(job_name, slurm_args, workload)

    success = wait_for_slurm_job(job_id, slurm_args.get("poll_interval", 10))

    # Print the slurm output log
    slurm_log_dir = os.path.join(LOG_DIR, "slurm")
    for ext in ["out", "err"]:
        log_path = os.path.join(slurm_log_dir, f"{job_name}_{job_id}.{ext}")
        if os.path.exists(log_path):
            log_output(f"\n--- slurm {ext} ({log_path}) ---")
            with open(log_path, "r") as f:
                for line in f:
                    line = line.rstrip()
                    print(line)
                    if log_file_path:
                        with open(log_file_path, "a") as lf:
                            lf.write(line + "\n")

    if not success:
        log_output(f"Slurm job for {loader} failed")
        sys.exit(1)


# ── Analysis ─────────────────────────────────────────────────────────────────

def run_analysis(run_name, renamed_dirs, comp_label):
    if len(renamed_dirs) != 3:
        log_output("Warning: Not all 3 runs completed, skipping analysis")
        return

    data_path = os.path.abspath(renamed_dirs["pytorch"])
    loadmem_path = os.path.abspath(renamed_dirs["load_mem"])
    synth_path = os.path.abspath(renamed_dirs["synthetic"])

    analysis_cmd = [
        "./run_analysis.sh",
        run_name,
        data_path,
        loadmem_path,
        synth_path,
    ]

    log_output(f"\n============================================")
    log_output(f"RUNNING ANALYSIS")
    log_output(f"============================================")
    log_output(f"Command: {' '.join(analysis_cmd)}")

    try:
        process = subprocess.Popen(
            analysis_cmd,
            cwd=ANALYSIS_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        if process.stdout:
            with open(log_file_path, "a") as f:
                for line in process.stdout:
                    line = line.rstrip()
                    print(line)
                    f.write(line + "\n")

        process.wait()
        if process.returncode != 0:
            log_output(f"Warning: run_analysis.sh failed with return code {process.returncode} (continuing)")
        else:
            log_output("Analysis completed successfully!")
    except Exception as e:
        log_output(f"Warning: Error running analysis: {e} (continuing)")

    # Event comparison
    data_label = f"{run_name}_r1_{comp_label}_{LOADER_LABELS['pytorch']}"
    loadmem_label = f"{run_name}_r2_{comp_label}_{LOADER_LABELS['load_mem']}"
    synth_label = f"{run_name}_r3_{comp_label}_{LOADER_LABELS['synthetic']}"
    cache_dir = os.path.join(ANALYSIS_DIR, "plots", run_name)

    event_cmp_cmd = [
        "python3", "compare_events.py",
        run_name,
        cache_dir,
        data_label,
        loadmem_label,
        synth_label,
    ]

    log_output(f"\n============================================")
    log_output(f"RUNNING EVENT COMPARISON")
    log_output(f"============================================")
    log_output(f"Command: {' '.join(event_cmp_cmd)}")

    try:
        process = subprocess.Popen(
            event_cmp_cmd,
            cwd=ANALYSIS_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        if process.stdout:
            with open(log_file_path, "a") as f:
                for line in process.stdout:
                    line = line.rstrip()
                    print(line)
                    f.write(line + "\n")

        process.wait()
        if process.returncode != 0:
            log_output(f"Event comparison failed with return code {process.returncode}")
        else:
            log_output("Event comparison completed successfully!")
    except Exception as e:
        log_output(f"Error running event comparison: {e}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    global log_file_path

    parser = argparse.ArgumentParser(description="Run DLIO benchmark suite")
    parser.add_argument("run_name", help="Name for this benchmark run")
    parser.add_argument("--config", default="resnet_pt",
                        help="Workload config name without .yaml extension (default: resnet_pt)")
    parser.add_argument("--nocompute", action="store_true",
                        help="Disable compute and communication in config")
    parser.add_argument("--dataloader-only", action="store_true", dest="dataloader_only",
                        help="Run only the pytorch data loader with nocompute (single run, no analysis)")

    # Slurm options
    slurm_group = parser.add_argument_group("slurm", "Slurm scheduler options")
    slurm_group.add_argument("--slurm", action="store_true",
                             help="Submit jobs via sbatch instead of running locally")
    slurm_group.add_argument("--partition", default=None,
                             help="Slurm partition (e.g. gpu, compute)")
    slurm_group.add_argument("--nodes", type=int, default=None,
                             help="Number of nodes (default: 1 from sbatch script)")
    slurm_group.add_argument("--ntasks-per-node", type=int, default=None, dest="ntasks_per_node",
                             help="Tasks per node (default: 4 from sbatch script)")
    slurm_group.add_argument("--gpus-per-node", type=int, default=None, dest="gpus_per_node",
                             help="GPUs per node (default: 4 from sbatch script)")
    slurm_group.add_argument("--time-limit", default=None, dest="time_limit",
                             help="Time limit (e.g. 02:00:00)")
    slurm_group.add_argument("--account", default=None,
                             help="Slurm account/allocation")
    slurm_group.add_argument("--poll-interval", type=int, default=10, dest="poll_interval",
                             help="Seconds between job status checks (default: 10)")

    args = parser.parse_args()

    run_name = args.run_name
    workload = args.config
    nocompute = args.nocompute or args.dataloader_only
    dataloader_only = args.dataloader_only
    comp_label = "nocomp" if nocompute else "comp"
    use_slurm = args.slurm

    slurm_args = {
        "partition": args.partition,
        "nodes": args.nodes,
        "ntasks_per_node": args.ntasks_per_node,
        "gpus_per_node": args.gpus_per_node,
        "time_limit": args.time_limit,
        "account": args.account,
        "poll_interval": args.poll_interval,
    }

    # Validate paths
    if not os.path.isdir(DLIO_DIR):
        print(f"Error: dlio_benchmark not found at {DLIO_DIR}")
        print(f"Run: bash {os.path.join(SCRIPT_DIR, 'setup.sh')} --clone-dlio")
        sys.exit(1)

    config_path = os.path.join(SCRIPT_DIR, "configs", f"{workload}.yaml")
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        sys.exit(1)

    config_path, dlio_config_path, hydra_output_dir = resolve_config_paths(workload)

    if not os.path.isdir(ANALYSIS_DIR):
        print(f"Warning: analysis dir not found at {ANALYSIS_DIR}")

    if use_slurm and not os.path.exists(SBATCH_SCRIPT):
        print(f"Error: sbatch script not found at {SBATCH_SCRIPT}")
        sys.exit(1)

    # Log file in dlio_benchmark's hydra_log dir
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file_path = os.path.join(LOG_DIR, "benchmark_suite_output.txt")

    with open(log_file_path, "w") as f:
        f.write("Starting Benchmark Suite\n")

    mode = "slurm (sbatch)" if use_slurm else "local"
    log_output(f"Execution mode: {mode}")
    log_output(f"Workload: {workload}")

    os.environ["DLIO_SLEEP_TIME"] = str(DLIO_SLEEP_TIME)
    os.environ["WORKLOAD"] = workload
    log_output(f"DLIO_SLEEP_TIME={DLIO_SLEEP_TIME}")

    renamed_dirs = {}

    if dataloader_only:
        # Single run: pytorch data loader with nocompute
        loader = "pytorch"
        log_output(f"\n============================================")
        log_output(f"DATALOADER-ONLY RUN (pytorch, nocompute)")
        log_output(f"============================================")

        update_config(loader, True, config_path, dlio_config_path)

        existing_dirs = set(os.listdir(hydra_output_dir)) if os.path.exists(hydra_output_dir) else set()

        if use_slurm:
            run_benchmark_slurm(run_name, 1, loader, slurm_args, workload)
        else:
            run_benchmark_local()

        current_dirs = set(os.listdir(hydra_output_dir))
        new_dirs = current_dirs - existing_dirs

        if new_dirs:
            new_dir = sorted(new_dirs)[-1]
            old_path = os.path.join(hydra_output_dir, new_dir)
            new_name = f"{run_name}_dataloader_only"
            new_path = os.path.join(hydra_output_dir, new_name)

            if os.path.exists(new_path):
                log_output(f"Removing existing directory: {new_path}")
                shutil.rmtree(new_path)
            os.rename(old_path, new_path)
            log_output(f"Renamed {old_path} -> {new_path}")
            renamed_dirs[loader] = new_path
        else:
            log_output(f"Warning: No new output directory found")

        log_output(f"\n============================================")
        log_output(f"DATALOADER-ONLY COMPLETE")
        log_output(f"============================================")
        for loader, path in renamed_dirs.items():
            log_output(f"  {loader}: {path}")
    else:
        for i, loader in enumerate(LOADERS, start=1):
            log_output(f"\n============================================")
            log_output(f"STARTING RUN {i}/3 WITH DATA_LOADER: {loader}")
            log_output(f"============================================")

            update_config(loader, nocompute, config_path, dlio_config_path)

            existing_dirs = set(os.listdir(hydra_output_dir)) if os.path.exists(hydra_output_dir) else set()

            if use_slurm:
                run_benchmark_slurm(run_name, i, loader, slurm_args, workload)
            else:
                run_benchmark_local()

            current_dirs = set(os.listdir(hydra_output_dir))
            new_dirs = current_dirs - existing_dirs

            if new_dirs:
                new_dir = sorted(new_dirs)[-1]
                old_path = os.path.join(hydra_output_dir, new_dir)
                label = LOADER_LABELS[loader]
                new_name = f"{run_name}_r{i}_{comp_label}_{label}"
                new_path = os.path.join(hydra_output_dir, new_name)

                if os.path.exists(new_path):
                    log_output(f"Removing existing directory: {new_path}")
                    shutil.rmtree(new_path)
                os.rename(old_path, new_path)
                log_output(f"Renamed {old_path} -> {new_path}")
                renamed_dirs[loader] = new_path
            else:
                log_output(f"Warning: No new output directory found after run {i}")

            log_output(f"Finished run with {loader}")
            time.sleep(2)

        # Summary
        log_output(f"\n============================================")
        log_output(f"BENCHMARK SUITE COMPLETE")
        log_output(f"============================================")
        for loader, path in renamed_dirs.items():
            log_output(f"  {loader}: {path}")

        run_analysis(run_name, renamed_dirs, comp_label)


if __name__ == "__main__":
    main()
