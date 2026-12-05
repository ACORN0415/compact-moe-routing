"""Sample GPU bytes owned by an independent benchmark's process tree."""

import argparse
import json
from pathlib import Path
from subprocess import Popen
from time import perf_counter_ns, sleep

import psutil
import pynvml as nvml


def processes(pid):
    try:
        return {pid, *(child.pid for child in psutil.Process(pid).children(recursive=True))}
    except psutil.NoSuchProcess:
        return {pid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(args.gpu_uuid)
    total = nvml.nvmlDeviceGetMemoryInfo(handle).total
    started = perf_counter_ns()
    trace = []
    unknown = set()
    with Popen(args.command) as child:
        while child.poll() is None:
            pids = processes(child.pid)
            allocations = {}
            for row in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if row.pid in pids:
                    if row.usedGpuMemory is not None and 0 <= row.usedGpuMemory <= total:
                        allocations[row.pid] = row.usedGpuMemory
                    else:
                        unknown.add(row.pid)
            trace.append([perf_counter_ns(), sum(allocations.values()), allocations])
            sleep(0.01)
    args.output.write_text(json.dumps({
        "process_tree_peak_bytes": max((count for _, count, _ in trace), default=0),
        "gpu_uuid": args.gpu_uuid, "unknown_bytes_pids": sorted(unknown), "monitor_start_ns": started,
        "min_sample_sleep_ms": 10, "exit_code": child.returncode, "trace": trace,
    }, separators=(",", ":")) + "\n")
    nvml.nvmlShutdown()
    raise SystemExit(child.returncode)


if __name__ == "__main__":
    main()
