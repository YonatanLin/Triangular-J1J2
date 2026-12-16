"""
Memory floor of a condor job whose memory grows slowly (e.g. the SU(2) DMRG, run by RunSU2DMRG.sh): keeps the memory of
the job at least floor_MB while its main process (pid) uses less, and logs the memory of the main process.

The cluster holds a job that uses less than 20% of its requested memory (checked after its first hour: "Job Is Wasting
Memory") and one that uses more than its request ("MEMORY EXCEEDED"). A DMRG run that grows its bond dimension, from
an initial state of a smaller D or over its stages, starts at a small fraction of its peak memory (YC9 D = 10000 ->
18000: 37 GB after an hour, 188 GB after 15 h), so no request satisfies both. This process fills the gap: it holds
ballast, chunks of memory it writes to (so that they are resident), of floor_MB minus the memory of the main process,
and frees chunks as the main process grows (the freed chunks go back to the system right away: numpy's large arrays
are mmap'ed by malloc and unmapped when freed), so that the job's memory is max(main process, floor_MB) up to one
chunk, never main process + floor_MB. With floor_MB above 20% of the request (RunSU2DMRG.sh: 25%), the job is never
under 20%. Condor's MemoryUsage of the job is its peak (it never decreases within a run in the job logs), so the
ballast satisfies the 20% rule as soon as it is allocated; it is kept up nonetheless, in case a check uses the current
memory.

Runs until the main process ends (Linux, /proc).
    python memory_floor.py <pid> <floor_MB> [--chunk_MB 1024] [--interval 10] [--log_every 600]
The log lines (stdout, RunSU2DMRG.sh: out_dir/memory.log): time, the main process's resident memory (RSS) and its
peak (VmHWM), the ballast, and their sum (the job's memory, without this process's own ~50 MB).
"""
import argparse
import math
import os
import sys
import time

try:
    import numpy as np
except ImportError:  # the python of the job has numpy; the fallback is for a bare python
    np = None


def read_status(pid):
    """ (VmRSS, VmHWM) of pid in MB, or None if it has ended (no process, or a zombie, which has no VmRSS) """
    try:
        with open(f"/proc/{pid}/status") as f:
            fields = dict(line.split(":", 1) for line in f if ":" in line)
    except (FileNotFoundError, ProcessLookupError):
        return None
    if "VmRSS" not in fields or fields.get("State", "").strip().startswith("Z"):
        return None
    to_MB = lambda value: int(value.split()[0]) / 1024  # kB
    return to_MB(fields["VmRSS"]), to_MB(fields.get("VmHWM", fields["VmRSS"]))


def allocate_chunk(chunk_MB):
    """ chunk_MB of memory, written to so that every page is resident """
    n = chunk_MB * 2 ** 20
    if np is not None:
        return np.ones(n, dtype=np.uint8)
    return bytearray(b"\x01") * n


def ballast_chunks(rss_MB, floor_MB, chunk_MB):
    """ the number of chunks that bring rss_MB up to floor_MB (the last chunk may overshoot it by < chunk_MB) """
    return max(0, math.ceil((floor_MB - rss_MB) / chunk_MB))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pid", type=int, help="the job's main process")
    parser.add_argument("floor_MB", type=float, help="the job's memory floor (0: only the log)")
    parser.add_argument("--chunk_MB", type=int, default=1024, help="ballast chunk size (default 1024)")
    parser.add_argument("--interval", type=float, default=10, help="seconds between checks (default 10)")
    parser.add_argument("--log_every", type=float, default=600, help="seconds between log lines (default 600)")
    args = parser.parse_args()
    if not os.path.exists(f"/proc/{args.pid}"):
        print(f"memory floor: no /proc/{args.pid} (not Linux, or the process ended): no floor", flush=True)
        return

    ballast = []
    t_log = -math.inf
    print(f"memory floor: {args.floor_MB:.0f} MB for pid {args.pid}, chunks of {args.chunk_MB} MB", flush=True)
    print("time, main RSS (MB), main peak (MB), ballast (MB), main RSS + ballast (MB)", flush=True)
    while True:
        status = read_status(args.pid)
        if status is None:
            break
        rss, hwm = status
        n = ballast_chunks(rss, args.floor_MB, args.chunk_MB)
        if n < len(ballast):
            del ballast[n:]  # freed (unmapped) right away
        while len(ballast) < n:
            ballast.append(allocate_chunk(args.chunk_MB))
        now = time.time()
        if now - t_log >= args.log_every:
            ballast_MB = len(ballast) * args.chunk_MB
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}, {rss:.0f}, {hwm:.0f}, {ballast_MB}, {rss + ballast_MB:.0f}",
                  flush=True)
            t_log = now
        time.sleep(args.interval)
    del ballast[:]
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: pid {args.pid} ended, ballast freed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
