"""Matched BadNets comparison over two Dirichlet betas."""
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
    "alphaguard": ["--native_alphaguard"],
}


def summarize(output, jobs):
    table = []
    for beta, method, gpu, folder, child in jobs:
        values = []
        metrics = folder / "metrics.csv"
        if metrics.exists():
            with metrics.open() as stream:
                values = [row for row in csv.DictReader(stream) if row.get("asr")]
        code = child.poll()
        row = dict(beta=beta, method=method, gpu=gpu, pid=child.pid, rounds=len(values),
                   status="running" if code is None else "failed", acc100="", asr100="",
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
    jobs = []
    for beta_index, beta in enumerate((0.1, 0.2)):
        for method_index, (method, flags) in enumerate(METHODS.items()):
            gpu = (beta_index + method_index) % 2
            folder = output / f"beta{beta:g}" / method
            folder.parent.mkdir(exist_ok=True)
            command = [sys.executable, "-u", str(ROOT / "src/ramp_mad_beta_eval.py"),
                       "--data", "cifar10", "--attack", "badnet", "--beta", str(beta),
                       "--kappa", "0.2", "--client0_cosine", "--rounds", "100",
                       "--device", f"cuda:{gpu}", "--output", str(folder), *flags]
            with folder.with_suffix(".console.log").open("xb") as console:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=console, stderr=subprocess.STDOUT)
            jobs.append((beta, method, gpu, folder, child))
            print("START", beta, method, "GPU", gpu, "PID", child.pid, flush=True)
    while True:
        table = summarize(output, jobs)
        if all(row["status"] != "running" for row in table):
            print("FINISHED", [(r["beta"], r["method"], r["status"]) for r in table], flush=True)
            return int(any(row["status"] != "completed" for row in table))
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(launch(Path(sys.argv[1]).resolve()))
