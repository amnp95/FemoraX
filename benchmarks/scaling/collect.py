#!/usr/bin/env python3
"""Collects the fully plastic scaling jobs' outputs into one CSV (docs/design.md, "Fully plastic scaling jobs").

    collect.py out.csv femorax-scaling.*.out

Each output of benchmarks/scaling/vista_scaling.sbatch that ran the box (not the box-writing jobs) gives one row: the
partition and nodes, the box, FemoraX's run summary (the gravity stage's time, the shaking's steps and time per step,
the whole run, the device-memory estimate of a process, the pieces' heaviest weight over the mean) and the job's
elapsed time from Slurm, with its node-hours, and the job's energy from Slurm's accounting (`sacct`'s
ConsumedEnergyRaw: the batch step and the run's steps added, the `.extern` step left out, which would count the nodes
twice; empty where sacct has none). The columns begin with those of Femora's
website/docs/assets/verification/performance-lonestar6.csv, so the performance page's figure script reads both.
"""
import argparse
import csv
import re
import subprocess
import sys

HARDWARE = {"gh": "NVIDIA GH200 (one H200 a node)", "gg": "NVIDIA Grace-Grace (144 cores a node)"}
SERIES = {"gh": "FemoraX, gh nodes (H200)", "gg": "FemoraX, gg nodes (144 Grace cores)"}
COLUMNS = ["series", "program", "hardware", "elements", "equations", "gravity_s", "shaking_steps",
           "shaking_ms_per_step", "total_s", "memory_gb", "notes", "partition", "nodes", "element",
           "heaviest_over_mean", "job_elapsed_s", "node_hours", "energy_mj", "job"]


def seconds(hms):
    """Slurm's elapsed time ([D-]HH:MM:SS) in seconds."""
    days = 0
    if "-" in hms:
        d, hms = hms.split("-")
        days = int(d)
    parts = [int(x) for x in hms.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def energy_mj(job):
    """The job's energy in megajoules from Slurm's accounting, or None."""
    try:
        out = subprocess.run(["sacct", "-j", str(job), "--noheader", "--parsable2", "--format=JobID,ConsumedEnergyRaw"],
                             capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    total, found = 0.0, False
    for line in out.splitlines():
        step, _, joules = line.partition("|")
        if "." not in step or step.endswith(".extern") or not joules.strip():
            continue
        total += float(joules)
        found = True
    return round(total / 1e6, 3) if found else None


def parse(path):
    """One job's row, or None for a job that did not finish a run."""
    text = open(path, errors="replace").read()
    head = re.search(r"^== .*?: (\d+) (\w+) nodes; the box (\d+) x (\d+) x (\d+) (\w+) \((\d+) elements\)", text, re.M)
    done = re.search(r"^femorax: done in ([\d.]+) s", text, re.M)
    if not head or not done:
        return None
    nodes, partition, element = int(head.group(1)), head.group(2), head.group(6)
    row = {"partition": partition, "nodes": nodes, "element": element, "total_s": float(done.group(1)),
           "series": SERIES.get(partition, f"FemoraX, {partition} nodes"), "hardware": HARDWARE.get(partition, partition),
           "notes": ""}
    commit = re.search(r"^femorax-commit: (\w+)", text, re.M)
    row["program"] = f"FemoraX {commit.group(1)}" if commit else "FemoraX"
    summary = re.search(r"^femorax: (\d+) equations, (\d+) elements; device memory estimate ([\d.]+) GB", text, re.M)
    if summary:
        row["equations"], row["elements"] = int(summary.group(1)), int(summary.group(2))
        row["memory_gb"] = float(summary.group(3))
    gravity = re.findall(r"^femorax: stage [^:]*\((?:elastic|plastic)\): .*, ([\d.]+) s$", text, re.M)
    if gravity:
        row["gravity_s"] = round(sum(float(g) for g in gravity), 3)
    shaking = re.search(r"^femorax: stage shaking: \w+, (\d+) steps .*\(([\d.]+) ms/step\)", text, re.M)
    if shaking:
        row["shaking_steps"], row["shaking_ms_per_step"] = int(shaking.group(1)), float(shaking.group(2))
    pieces = re.search(r"^femorax: pieces[^:]*: \d+ pieces .*?the heaviest ([\d.]+) times the mean", text, re.M)
    if pieces:
        row["heaviest_over_mean"] = float(pieces.group(1))
    # sacct: the job's own line (JobID without a step suffix), Elapsed second.
    job = re.search(r"^(\d+)\s+(\S+)\s+(\d+)\s", text, re.M)
    if job:
        row["job"] = job.group(1)
        row["job_elapsed_s"] = seconds(job.group(2))
        row["node_hours"] = round(row["job_elapsed_s"] * nodes / 3600, 2)
        energy = energy_mj(row["job"])
        if energy is not None:
            row["energy_mj"] = energy
    if re.search(r"^exit [1-9]", text, re.M):
        row["notes"] = "the run exited with an error"
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("outputs", nargs="+")
    a = ap.parse_args()
    rows = [r for r in (parse(p) for p in a.outputs) if r]
    rows.sort(key=lambda r: (r["partition"], r["element"], r.get("elements", 0), r["nodes"]))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{len(rows)} runs of {len(a.outputs)} outputs -> {a.out}; node-hours "
          f"{sum(r.get('node_hours', 0) for r in rows):.1f}", file=sys.stderr)


if __name__ == "__main__":
    main()
