"""Run seven existing CIFAR10 benchmarks with three training slots per GPU."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ATTACKS = ["badnet", "pgd", "DBA", "neurotoxin", "altermin", "model_replacement", "dynamic_trigger"]


def report(output, results, final=False):
    fields = ["attack", "gpu", "status", "rounds", "clean_acc_pct", "asr_pct",
              "clipped_coordinate_ratio", "update_retention_ratio", "clipping_magnitude",
              *[f"class_{i}_acc_pct" for i in range(10)]]
    table = []
    for attack in ATTACKS:
        row = dict(results[attack], attack=attack)
        path = output / attack / "metrics.csv"
        if path.is_file():
            with path.open() as stream:
                metrics = [r for r in csv.DictReader(stream) if r.get("asr")]
            if metrics:
                last = metrics[-1]
                row.update(rounds=int(last["round"]), clean_acc_pct=100*float(last["clean_acc"]),
                           asr_pct=100*float(last["asr"]))
                for field in ("clipped_coordinate_ratio", "update_retention_ratio", "clipping_magnitude"):
                    row[field] = last[field]
                for i in range(10):
                    value = last[f"class_{i}_acc"]
                    row[f"class_{i}_acc_pct"] = 100*float(value) if value else None
        table.append(row)
    tmp = output / "summary.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(output / "summary.csv")
    if not final:
        return
    labels = [r["attack"].replace("_", " ") for r in table]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, field, color, title in zip(axes, ("clean_acc_pct", "asr_pct"),
                                       ("#245B83", "#A63D48"), ("Clean ACC", "ASR")):
        values = [r.get(field, 0) if r["status"] == "completed" else 0 for r in table]
        ax.barh(labels, values, color=color)
        for i, (row, val) in enumerate(zip(table, values)):
            text = f"{val:.2f}%" if row["status"] == "completed" else row["status"]
            ax.text(val + 1, i, text, va="center", fontsize=9)
        ax.set(xlim=(0, 108), xlabel="%", title=title)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", alpha=.4)
        ax.set_axisbelow(True)
    fig.suptitle("CIFAR10 / ResNet9 / beta=0.5 / MAD clipping kappa=1 / round 100")
    fig.savefig(output / "final_acc_asr.png", dpi=250)
    plt.close(fig)


def launch(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "summary.csv").exists() or any((output/a).exists() for a in ATTACKS):
            raise SystemExit("Batch directory already has results")
        env = dict(os.environ, TZ="Asia/Shanghai", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
        results = {a: {"status": "pending"} for a in ATTACKS}
        active = {}
        pending = iter(ATTACKS)
        while True:
            for slot, (attack, child) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                config_path = output / attack / "config.json"
                cfg = json.loads(config_path.read_text()) if config_path.exists() else {}
                completed = code == 0 and cfg.get("status") == "completed" and cfg.get("observed_rounds") == 100
                results[attack]["status"] = "completed" if completed else "failed"
                print(f"{results[attack]['status'].upper()} {attack} exit={code}", flush=True)
                del active[slot]
            for slot in range(6):
                if slot in active:
                    continue
                attack = next(pending, None)
                if attack is None:
                    break
                gpu = slot % 2
                command = [sys.executable, "-u", str(ROOT/"src/ramp_mad_eval.py"), "--data", "cifar10",
                           "--attack", attack, "--kappa", "1", "--clip_epsilon", "1e-7",
                           "--device", f"cuda:{gpu}", "--rounds", "100", "--output", str(output/attack)]
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL)
                active[slot] = (attack, child)
                results[attack].update(status="running", gpu=gpu)
                print(f"START {attack} GPU={gpu} PID={child.pid}", flush=True)
            report(output, results, final=not active)
            if not active:
                return int(any(r["status"] == "failed" for r in results.values()))
            time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(launch(Path(sys.argv[1]).resolve()))
