#!/usr/bin/env python3
"""
MPI benchmark harness for TriC-lite and the DiTriC steps.
Compatible with Python 3.5 (the container's Python): no f-strings, no type hints, no text=.

Run from the project folder inside the cluster, e.g.:
  ./cluster.sh exec python3 scripts/benchmark.py --algos tric step1_id step1 --procs 1 2 4 --trials 3

Output: <out-dir>/raw_runs.csv (one row per run, written as we go) and <out-dir>/summary.csv.
Every run is checked: the program must really use P ranks (RANKS=P) and, for the Table II graphs,
the triangle count must equal the published value. A wrong count stops the benchmark.
"""
import argparse
import csv
import os
import shlex
import statistics
import subprocess
import sys
import time

SNAP_GRAPHS = [
    "datasets/ca-GrQc.txt", "datasets/facebook_combined.txt", "datasets/p2p-Gnutella30.txt",
    "datasets/ca-AstroPh.txt", "datasets/email-Enron.txt", "datasets/soc-Slashdot0811.txt",
    "datasets/amazon0601.txt", "datasets/roadNet-CA.txt",
]
# Published triangle counts (Table II of the TriC paper), keyed by file name.
EXPECTED_TRIANGLES = {
    "ca-GrQc.txt": 48260, "facebook_combined.txt": 1612010, "p2p-Gnutella30.txt": 1590,
    "ca-AstroPh.txt": 1351441, "email-Enron.txt": 727044, "soc-Slashdot0811.txt": 551724,
    "amazon0601.txt": 3986507, "roadNet-CA.txt": 120676,
}
RAW_FIELDS = ["timestamp", "dataset", "algo", "procs", "relabel", "max_buf_mb", "trial", "vertices", "edges",
              "triangles", "wedges_examined", "bytes_sent", "messages_sent", "total_time_sec",
              "comm_time_sec", "mpi_wait_sec", "peak_rss_kb"]
SUMMARY_FIELDS = ["dataset", "algo", "procs", "relabel", "max_buf_mb", "trials", "vertices", "edges",
                  "triangles", "wedges_examined", "bytes_sent", "messages_sent", "median_total_sec",
                  "min_total_sec", "mean_total_sec", "std_total_sec", "median_comm_sec",
                  "median_wait_sec", "max_peak_rss_kb", "n_outliers"]
# main.cpp prints:  ALGO=.. RANKS=.. V=.. E=.. TRIANGLES=.. WEDGES=.. BYTES_SENT=.. MSGS=.. WAIT_S=.. TIME_S=.. PEAK_RSS_KB=.. [COMM_S=..]
KEYMAP = {"V": "vertices", "E": "edges", "TRIANGLES": "triangles", "WEDGES": "wedges_examined",
          "BYTES_SENT": "bytes_sent", "MSGS": "messages_sent", "TIME_S": "total_time_sec",
          "COMM_S": "comm_time_sec", "WAIT_S": "mpi_wait_sec", "PEAK_RSS_KB": "peak_rss_kb"}


def parse_line(stdout):
    """Return the dict of KEY=VALUE tokens from the (single) result line that starts with ALGO=."""
    for line in stdout.splitlines():
        if line.startswith("ALGO="):
            kv = {}
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            return kv
    return None


def run_single(mpirun, binary, dataset, algo, procs, relabel, max_buf_mb, timeout):
    cmd = shlex.split(mpirun) + ["-np", str(procs), binary, "--graph", dataset, "--algo", algo]
    if relabel:
        cmd.append("--relabel")
    if algo == "step3" and max_buf_mb > 0:
        cmd += ["--max-buf", str(max_buf_mb * 1024 * 1024)]       # main.cpp expects BYTES
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError("Command failed (rc={}): {}\nSTDERR:\n{}\nSTDOUT:\n{}".format(
            res.returncode, " ".join(cmd), res.stderr, res.stdout))
    kv = parse_line(res.stdout)
    if kv is None:
        raise RuntimeError("No result line in output of: {}\n{}".format(" ".join(cmd), res.stdout))
    if kv.get("ALGO") != algo or int(kv.get("RANKS", "-1")) != procs:
        raise RuntimeError("Wrong run: wanted algo={} P={}, got {}. (RANKS=1 for every rank usually means the "
                           "launcher started separate single processes.)".format(algo, procs, kv))
    if "COMM_S" not in kv:
        raise RuntimeError("Output has no COMM_S field: ./tc_mpi is an old build. Rebuild with ./cluster.sh up size=4.")
    out = {}
    for k, name in KEYMAP.items():
        out[name] = kv.get(k, "0")
    expected = EXPECTED_TRIANGLES.get(os.path.basename(dataset))
    if expected is not None and int(out["triangles"]) != expected:
        raise RuntimeError("WRONG COUNT: {} algo={} P={} gave {} triangles, expected {}".format(
            dataset, algo, procs, out["triangles"], expected))
    return out


def record_placement(mpirun, procs_list, out_dir, timeout):
    """Run 'hostname' on P ranks and write how many ranks landed on each host (the report must state rank placement).
    Uses the launcher exactly as given: in the Alpine cluster plain 'mpirun' already spreads ranks over all
    containers through HYDRA_HOST_FILE=/etc/opt/hosts (no --hostfile / --allow-run-as-root needed or accepted)."""
    lines = []
    for p in procs_list:
        res = subprocess.run(shlex.split(mpirun) + ["-np", str(p), "hostname"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError("placement check failed: " + res.stderr)
        counts = {}
        for h in res.stdout.split():
            counts[h] = counts.get(h, 0) + 1
        lines.append("P={}: {}".format(p, ", ".join("{} x{}".format(h, counts[h]) for h in sorted(counts))))
    path = os.path.join(out_dir, "placement.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("[PLACEMENT] " + " | ".join(lines), flush=True)


def record_environment(out_dir):
    """Write what the report must state about the machine (as seen from inside the container).
    Docker/host details are NOT visible here: add 'docker version' and the host model by hand."""
    cmds = [("date", "date"), ("kernel", "uname -a"),
            ("cpu model", "grep -m1 'model name' /proc/cpuinfo"), ("cpus visible (nproc)", "nproc"),
            ("memory", "grep -m2 -E 'MemTotal|MemAvailable' /proc/meminfo"),
            ("mpi", "mpichversion 2>/dev/null | head -3 || true"), ("mpirun", "mpirun -version 2>&1 | head -2"),
            ("g++", "g++ --version | head -1"), ("python", "python3 --version 2>&1")]
    lines = []
    for name, cmd in cmds:
        res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True)
        lines.append("{}: {}".format(name, " | ".join(x.strip() for x in res.stdout.strip().splitlines())))
    path = os.path.join(out_dir, "environment.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("[ENV] wrote " + path, flush=True)


def aggregate(raw_rows):
    groups = {}
    order = []
    for r in raw_rows:
        key = (r["dataset"], r["algo"], int(r["procs"]), r["relabel"], int(r["max_buf_mb"]))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)
    out = []
    for key in order:
        rows = groups[key]
        totals = [float(x["total_time_sec"]) for x in rows]
        comms = [float(x["comm_time_sec"]) for x in rows]
        waits = [float(x["mpi_wait_sec"]) for x in rows]
        first = rows[0]
        if len(set(x["triangles"] for x in rows)) != 1:
            raise RuntimeError("Triangle count changed between trials for {}".format(key))
        out.append({
            "dataset": key[0], "algo": key[1], "procs": str(key[2]), "relabel": key[3], "max_buf_mb": str(key[4]),
            "trials": str(len(rows)), "vertices": first["vertices"], "edges": first["edges"],
            "triangles": first["triangles"], "wedges_examined": first["wedges_examined"],
            "bytes_sent": first["bytes_sent"], "messages_sent": first["messages_sent"],
            "median_total_sec": "{:.6f}".format(statistics.median(totals)),
            "min_total_sec": "{:.6f}".format(min(totals)),
            "mean_total_sec": "{:.6f}".format(statistics.mean(totals)),
            "std_total_sec": "{:.6f}".format(statistics.stdev(totals) if len(totals) > 1 else 0.0),
            "median_comm_sec": "{:.6f}".format(statistics.median(comms)),
            "median_wait_sec": "{:.6f}".format(statistics.median(waits)),
            "max_peak_rss_kb": str(max(int(float(x["peak_rss_kb"])) for x in rows)),
            # trials slower than 3x the median (or <= 0): usually a clock step or a noisy neighbour; report median
            "n_outliers": str(sum(1 for t in totals if t <= 0 or t > 3 * statistics.median(totals))),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description="Benchmark TriC-lite and DiTriC steps.")
    ap.add_argument("--binary", default="./tc_mpi")
    ap.add_argument("--mpirun", default="mpirun",
                    help="launcher command (default: plain 'mpirun'; the Alpine image sets HYDRA_HOST_FILE so it "
                         "already spreads ranks over all containers)")
    ap.add_argument("--algos", nargs="+", default=["tric", "step1_id", "step1"])
    ap.add_argument("--procs", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--datasets", nargs="+", default=SNAP_GRAPHS)
    ap.add_argument("--relabel-modes", nargs="+", choices=["off", "on"], default=["off"],
                    help="'on' = random vertex relabelling (changes the partition, not the graph)")
    ap.add_argument("--buf-mb", nargs="+", type=int, default=[1, 4, 16], help="buffer caps (MB), step3 only")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--warmup", action="store_true", help="one unrecorded run per configuration")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--no-placement", action="store_true", help="skip the rank-placement check")
    ap.add_argument("--single-container", action="store_true",
                    help="force ALL ranks onto the container running this script (adds '-hosts localhost' to the "
                         "launcher; needed because ./cluster.sh exec splits quoted arguments on spaces)")
    args = ap.parse_args()

    if args.single_container:
        args.mpirun += " -hosts localhost"
    datasets = [d for d in args.datasets if os.path.isfile(d) or d.startswith("GEN:")]
    missing = [d for d in args.datasets if d not in datasets]
    if missing:
        print("[WARN] skipping missing datasets: " + ", ".join(missing), file=sys.stderr)
    if not datasets:
        print("[ERROR] no valid dataset", file=sys.stderr)
        return 1
    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)
    raw_path = os.path.join(args.out_dir, "raw_runs.csv")
    summary_path = os.path.join(args.out_dir, "summary.csv")
    raw_rows = []
    record_environment(args.out_dir)
    if not args.no_placement:
        record_placement(args.mpirun, args.procs, args.out_dir, args.timeout)
    with open(raw_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for ds in datasets:
            for algo in args.algos:
                bufs = args.buf_mb if algo == "step3" else [0]
                for buf in bufs:
                    for mode in args.relabel_modes:
                        relabel = (mode == "on")
                        for p in args.procs:
                            try:
                                if args.warmup:
                                    run_single(args.mpirun, args.binary, ds, algo, p, relabel, buf, args.timeout)
                                for t in range(1, args.trials + 1):
                                    m = run_single(args.mpirun, args.binary, ds, algo, p, relabel, buf, args.timeout)
                                    for attempt in range(2):       # a time <= 0 is impossible: the clock jumped, run again
                                        if float(m["total_time_sec"]) > 0:
                                            break
                                        print("[RETRY] non-positive time {} (clock jump?) - repeating".format(
                                            m["total_time_sec"]), flush=True)
                                        m = run_single(args.mpirun, args.binary, ds, algo, p, relabel, buf, args.timeout)
                                    row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                           "dataset": os.path.basename(ds), "algo": algo, "procs": str(p),
                                           "relabel": str(relabel), "max_buf_mb": str(buf), "trial": str(t)}
                                    row.update(m)
                                    raw_rows.append(row)
                                    writer.writerow(row)
                                    fh.flush()      # keep partial results if the run is interrupted
                                    print("[OK] {} {} P={} relabel={} buf={} trial={}/{} T={} time={}s bytes={} rss={}KB".format(
                                        row["dataset"], algo, p, relabel, buf, t, args.trials, row["triangles"],
                                        row["total_time_sec"], row["bytes_sent"], row["peak_rss_kb"]), flush=True)
                            except subprocess.TimeoutExpired:
                                print("[TIMEOUT] {} {} P={} relabel={} buf={} exceeded {}s - skipping".format(
                                    os.path.basename(ds), algo, p, relabel, buf, args.timeout), flush=True)
    summaries = aggregate(raw_rows)
    with open(summary_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)
    print("[DONE] {} raw rows -> {}, {} summary rows -> {}".format(len(raw_rows), raw_path, len(summaries), summary_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
