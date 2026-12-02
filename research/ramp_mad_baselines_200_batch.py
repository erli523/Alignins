"""Run the 200-round FedAvg and equal AlphaGuard baselines for BadNets."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time


ROUNDS = 200
METHODS = {
    "fedavg": ["--fedavg"],
    "alphaguard_equal_zgt1.0": ["--native_alphaguard", "--equal_retained_weights"],
}
PARTITIONS = ("iid", "beta0.9", "beta0.8", "beta0.7")
GPU_SLOTS = (0, 1)
ROOT = Path(__file__).resolve().parents[1]


def metrics(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return [row for row in csv.DictReader(stream) if row.get("asr")]


def summarize(output, jobs):
    summary = []
    for job in jobs:
        folder = output / job["split"] / job["method"]
        rows = metrics(folder / "metrics.csv")
        child = job.get("child")
        status = "pending"
        if child is not None:
            code = child.poll()
            if code is None:
                status = "running"
            elif code == 0 and [int(row["round"]) for row in rows] == list(range(1, ROUNDS + 1)):
                config = json.loads((folder / "config.json").read_text())
                status = "completed" if config["status"] == "completed" else "failed"
            else:
                status = "failed"
        final = rows[-1] if rows else {}
        tail = rows[-10:] if status == "completed" else []
        summary.append(dict(
            split=job["split"], method=job["method"], gpu=job.get("gpu", ""),
            pid=child.pid if child is not None else "", status=status, rounds=len(rows),
            acc_latest_pct=100 * float(final["clean_acc"]) if final else "",
            asr_latest_pct=100 * float(final["asr"]) if final else "",
            acc_last10_pct=100 * mean(float(row["clean_acc"]) for row in tail) if tail else "",
            asr_last10_pct=100 * mean(float(row["asr"]) for row in tail) if tail else "",
        ))
    temp = output / "baselines_summary.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    temp.replace(output / "baselines_summary.csv")
    return summary


def launch(output):
    jobs = [dict(split=split, method=method) for split in PARTITIONS for method in METHODS]
    pending = iter(jobs)
    active = {}
    env = dict(os.environ, TZ="Asia/Shanghai", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    while True:
        for slot, gpu in enumerate(GPU_SLOTS):
            previous = active.get(slot)
            if previous is not None and previous.poll() is None:
                continue
            if previous is not None:
                del active[slot]
            job = next(pending, None)
            if job is None:
                continue
            split, method = job["split"], job["method"]
            folder = output / split / method
            folder.parent.mkdir(exist_ok=True)
            partition = ["--iid"] if split == "iid" else ["--beta", split[4:]]
            args = [sys.executable, "-u", str(ROOT / "src/ramp_mad_zthreshold_eval.py"),
                    "--data", "cifar10", "--attack", "badnet",
                    "--z_threshold", "1.0", "--rounds", str(ROUNDS),
                    "--client_lr", "0.1", "--seed", "0", "--client0_cosine",
                    "--device", f"cuda:{gpu}", "--output", str(folder), *partition, *METHODS[method]]
            with (folder.parent / (folder.name + ".console.log")).open("xb") as console:
                child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=console,
                                         stderr=subprocess.STDOUT, cwd=ROOT, env=env)
            active[slot] = child
            job.update(child=child, gpu=gpu)
            print("START", split, method, gpu, child.pid, flush=True)
        summary = summarize(output, jobs)
        if not active:
            return int(any(row["status"] != "completed" for row in summary))
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(launch(Path(sys.argv[1]).resolve()))
