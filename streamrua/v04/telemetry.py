"""Sample only the GPUs allocated to this run. Timestamps use the host clock."""

import os
import subprocess
import threading
import time
from contextlib import contextmanager


@contextmanager
def gpu_trace(root, cards):
    if not cards:
        yield
        return
    args = [
        "nvidia-smi",
        "-i",
        ",".join(cards),
        "--query-gpu=index,memory.used,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
        "--loop-ms=200",
    ]
    with (root / "gpu.csv").open("x", buffering=1) as f:
        print("monotonic_ns,index,used_mib,util_pct,power_w", file=f)
        process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
        )

        def read():
            for row in process.stdout:
                fields = row.strip().split(", ")
                if len(fields) == 4 and fields[0].isdigit():
                    print(time.monotonic_ns(), *fields, sep=",", file=f)

        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            worker.join()
            process.stdout.close()
