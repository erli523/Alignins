"""Matched BadNets comparison over IID and three Dirichlet betas."""
from collections import deque
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "pure_mad": [],
    "median_sign": ["--align_median_sign"],
    "fedavg": ["--fedavg"],
    "alphaguard_equal": ["--native_alphaguard", "--equal_retained_weights"],
    "alphaguard": ["--native_alphaguard"],
}


def summarize(output, jobs):
    table = []
    for split, method, gpu, folder, child in jobs:
        values = []
        metrics = folder / "metrics.csv"
        if metrics.exists():
            with metrics.open() as stream:
                values = [row for row in csv.DictReader(stream) if row.get("asr")]
        code = child.poll() if child is not None else None
        row = dict(split=split, method=method, gpu=gpu, pid=child.pid if child else "", rounds=len(values),
                   status="pending" if child is None else "running" if code is None else "failed", acc100="", asr100="",
                   acc_last10="", asr_last10="")
        if code == 0:
            status = json.loads((folder / "config.json").read_text())["status"]
            if status == "completed" and [int(v["round"]) for v in values] == list(range(1, 101)):
                row.update(status="completed", acc100=100*float(values[-1]["clean_acc"]),
                           asr100=100*float(values[-1]["asr"]),
                           acc_last10=100*mean(float(v["clean_acc"]) for v in values[-10:]),
                           asr_last10=100*mean(float(v["asr"]) for v in values[-10:]))
        table.append(row)
    tmp = output / "summary.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(output / "summary.csv")
    return table


def launch(output):
    if list(output.iterdir()) != [output / "launcher.log"]:
        raise SystemExit("Expected a fresh batch directory")
    env = dict(os.environ, TZ="Asia/Shanghai", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    jobs = [[split, method, "", output / split / method, None]
            for split in ("iid", "beta0.9", "beta0.8", "beta0.7") for method in METHODS]
    pending = deque(jobs)
    active = {}
    slots = (0, 1, 0, 1)
    while True:
        for slot, child in list(active.items()):
            if child.poll() is not None:
                del active[slot]
        for slot, gpu in enumerate(slots):
            if slot in active or not pending:
                continue
            job = pending.popleft()
            split, method, _, folder, _ = job
            folder.parent.mkdir(exist_ok=True)
            partition_args = ["--iid"] if split == "iid" else ["--beta", split[4:]]
            command = [sys.executable, "-u", str(ROOT / "src/ramp_mad_zthreshold_eval.py"),
                       "--data", "cifar10", "--attack", "badnet", "--kappa", "0.2",
                       "--client0_cosine", "--z_threshold", "1.3", "--rounds", "100", "--device", f"cuda:{gpu}",
                       "--output", str(folder), *partition_args, *METHODS[method]]
            with folder.with_suffix(".console.log").open("xb") as console:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=console, stderr=subprocess.STDOUT)
            job[2], job[4] = gpu, child
            active[slot] = child
            print("START", split, method, "GPU", gpu, "PID", child.pid, flush=True)
        table = summarize(output, jobs)
        if not active and not pending:
            print("FINISHED", [(r["split"], r["method"], r["status"]) for r in table], flush=True)
            return int(any(row["status"] != "completed" for row in table))
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(launch(Path(sys.argv[1]).resolve()))
