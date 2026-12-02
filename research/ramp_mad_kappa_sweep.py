"""Sweep MAD clipping strength with three workers per defense variant."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import deque
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ROUNDS = 100
ATTACKS = ("badnet", "pgd")
KAPPAS = {"pure_mad": (0.2, 0.3, 0.5, 0.7, 0.9),
          "median_sign": (0.2, 0.3, 0.5, 0.7, 0.9)}
SLOTS = (("pure_mad", 0), ("pure_mad", 1), ("pure_mad", 0),
         ("median_sign", 1), ("median_sign", 0), ("median_sign", 1))
FIELDS = ["variant", "attack", "kappa", "gpu", "pid", "status", "rounds",
          "acc_100_pct", "asr_100_pct", "acc_91_100_pct", "asr_91_100_pct", "exit_code"]


def write_summary(output, jobs):
    rows = []
    for job in jobs:
        row = {key: job.get(key, "") for key in FIELDS}
        path = job["directory"] / "metrics.csv"
        if path.exists():
            with path.open() as stream:
                rounds = [r for r in csv.DictReader(stream) if r.get("asr")]
            row["rounds"] = len(rounds)
            if row["status"] == "completed":
                for field, metric in [("acc", "clean_acc"), ("asr", "asr")]:
                    row[f"{field}_100_pct"] = f"{100 * float(rounds[-1][metric]):.4f}"
                    row[f"{field}_91_100_pct"] = f"{100 * mean(float(r[metric]) for r in rounds[-10:]):.4f}"
        rows.append(row)

    csv_tmp = output / "summary.csv.tmp"
    with csv_tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    csv_tmp.replace(output / "summary.csv")

    lines = ["# CIFAR10 MAD kappa sweep", "",
             "ResNet9, Non-IID beta 0.5, 100 rounds, seed 0. Each result cell shows Clean ACC / ASR.", ""]
    for attack in ATTACKS:
        lines.extend([f"## {attack}", "",
                      "| Variant | Kappa | Status | Round 100 | Mean rounds 91–100 |",
                      "|---|---:|---|---:|---:|"])
        for row in rows:
            if row["attack"] != attack:
                continue
            status = f'{row["status"]} ({row["rounds"] or 0}/100)'
            if row["status"] == "completed":
                final = f'{row["acc_100_pct"]}% / {row["asr_100_pct"]}%'
                tail = f'{row["acc_91_100_pct"]}% / {row["asr_91_100_pct"]}%'
            else:
                final = tail = "—"
            lines.append(f'| {row["variant"]} | {row["kappa"]:g} | {status} | {final} | {tail} |')
        lines.append("")
    tmp = output / "ACC_ASR对比表.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(output / "ACC_ASR对比表.md")


def launch(output, append_missing=False):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        if append_missing:
            print("Waiting for the running sweep to release its lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX if append_missing else fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = output / "summary.csv"
        existing = {}
        if summary.exists():
            if not append_missing:
                raise SystemExit("Batch directory already has results")
            with summary.open() as stream:
                existing = {
                    (row["variant"], row["attack"], float(row["kappa"])): row
                    for row in csv.DictReader(stream)
                }
            if any(row["status"] not in ("completed", "failed") for row in existing.values()):
                raise SystemExit("Previous sweep exited with unfinished jobs. Inspect its launcher log.")
        elif append_missing:
            raise SystemExit("Expected a previous sweep summary")
        jobs = [
            dict(variant=variant, attack=attack, kappa=kappa, status="pending",
                 directory=output / variant / attack / f"kappa{kappa:g}")
            for variant, kappas in KAPPAS.items() for kappa in kappas for attack in ATTACKS
        ]
        if append_missing:
            for job in jobs:
                key = (job["variant"], job["attack"], job["kappa"])
                if key in existing:
                    row = existing[key]
                    job.update({k: row[k] for k in ("status", "gpu", "pid", "exit_code")})
                elif job["directory"].exists():
                    raise SystemExit(f"Results directory already exists: {job['directory']}")
        pending = {
            variant: deque(j for j in jobs if j["variant"] == variant and j["status"] == "pending")
            for variant in KAPPAS
        }
        active = {}
        env = dict(os.environ, TZ="Asia/Shanghai", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        while True:
            for slot, (job, child) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                config_file = job["directory"] / "config.json"
                metrics_file = job["directory"] / "metrics.csv"
                ok = False
                if code == 0 and config_file.exists() and metrics_file.exists():
                    config = json.loads(config_file.read_text())
                    with metrics_file.open() as stream:
                        observed = [int(r["round"]) for r in csv.DictReader(stream)]
                    ok = config["status"] == "completed" and observed == list(range(1, ROUNDS + 1))
                job.update(status="completed" if ok else "failed", exit_code=code)
                print(job["status"].upper(), job["directory"], "exit", code, flush=True)
                del active[slot]
            for slot, (variant, gpu) in enumerate(SLOTS):
                if slot in active or not pending[variant]:
                    continue
                job = pending[variant].popleft()
                directory = job["directory"]
                directory.parent.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable, "-u", str(ROOT / "src/ramp_mad_eval.py"),
                    "--data", "cifar10", "--attack", job["attack"], "--kappa", str(job["kappa"]),
                    "--clip_epsilon", "1e-7", "--rounds", str(ROUNDS), "--client_lr", "0.1", "--seed", "0",
                    "--device", f"cuda:{gpu}", "--client0_cosine", "--output", str(directory),
                ]
                if variant == "median_sign":
                    command.append("--align_median_sign")
                with directory.with_suffix(directory.suffix + ".console.log").open("wb") as console:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=console, stderr=subprocess.STDOUT)
                job.update(status="running", gpu=gpu, pid=child.pid)
                active[slot] = job, child
                print("START", variant, job["attack"], job["kappa"], "GPU", gpu, "PID", child.pid, flush=True)
            write_summary(output, jobs)
            if not active:
                return int(any(j["status"] == "failed" for j in jobs))
            time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--append-missing", action="store_true")
    args = parser.parse_args()
    raise SystemExit(launch(args.output.resolve(), args.append_missing))
