# DiTriC: Distributed Triangle Counting in MPI

C++17 / MPI implementation of **DiTriC** (Distributed Triangle Counting) alongside the **TriC-lite** baseline, featuring degree-based vertex relabeling, wedge-grouped target deduplication, prefix trimming, and bounded-memory superstep batching ($B_{\max}$).

---

## Repository Structure

```text
.
├── include/                  # C++17 headers for CSR representation, partitioning, and algorithms
├── src/
│   ├── main.cpp              # CLI entry point, MPI setup, timing, and RSS instrumentation
│   ├── dist_csr.cpp          # 1D vertex-partitioned Distributed CSR construction & degree relabeling
│   ├── tric_lite.cpp         # Unbounded TriC-lite baseline (`tric`)
│   ├── ditric.cpp            # Progressive DiTriC implementations (`step1_id`, `step1`, `step2`, `step3`)
│   └── test_utils.cpp        # Synthetic graph generators (`GEN:KN`, `GEN:STAR`, `GEN:GNP`, `GEN:RMAT`) & brute-force oracle
├── scripts/
│   ├── verify.py             # Automated correctness suite against brute-force oracle & SNAP ground truth
│   ├── benchmark.py          # Multi-trial benchmark harness logging runtime, MPI bytes, and peak RSS
│   ├── gen_memory_graph.py   # Skewed/hub graph generator helper
│   └── analyze_spearman.py   # Rank-correlation and scaling analysis script
├── datasets/                 # SNAP edge-list datasets (gitignored; place `.txt` files here)
├── evidence/                 # Verified logs, commit binding (`COMMIT.txt`), and benchmark CSVs
│   ├── README.md             # Session provenance, isolation rules, and artifact index
│   ├── COMMIT.txt            # Exact Git commit hash (`git rev-parse HEAD`) tied to the final code & logs
│   ├── baseline_single/      # Initial single-node baseline validation runs
│   ├── baseline_cluster/     # Initial 4-container cluster baseline fidelity runs
│   ├── results_main/         # Controlled 3-trial sweep across all 5 algorithms, 8 SNAP graphs, P={1,2,4}
│   ├── results_mem/          # Targeted memory & `--buf-mb` sweep on `soc-Slashdot0811` & `GEN:RMAT:15:16:42`
│   └── verify_*              # Complete `--random20` and `--snap` verification logs (`failures=0`)
└── Makefile                  # Build configuration (`mpicxx -O3 -std=c++17`)
```

---

## Algorithms Implemented

| `--algo` Flag | Description | Key Optimization |
| :--- | :--- | :--- |
| `tric` | TriC-lite baseline | Unbounded all-to-all open-wedge exchange |
| `step1_id` | DiTriC Step 1 (ID order) | Directed acyclic orientation ($u \prec v$ by vertex ID) |
| `step1` | DiTriC Step 1 (Degree order) | Degree-based vertex relabeling to bound degeneracy and wedge fan-out |
| `step2` | DiTriC Step 2 | Wedge-grouped target deduplication + prefix trimming (sends each target once per partition) |
| `step3` | DiTriC Step 3 | Bounded-buffer superstep batching (`--buf-mb`) capping peak memory on hub-skewed graphs |

---

## Build Instructions

Compile with an MPI C++17 compiler (tested with MPICH / `mpicxx` on an Alpine MPICH Docker cluster):

```bash
make -B
```

This produces the `./tc_mpi` executable.

---

## CLI Usage

```bash
mpirun -np 4 ./tc_mpi --graph datasets/soc-Slashdot0811.txt --algo step3 --buf-mb 4
```

### Supported Flags
* `--graph <path | spec>`: Path to an undirected SNAP edge-list `.txt` file, `MOCK_K4`, or a synthetic generator spec:
  * `GEN:KN:<N>` (complete graph on $N$ vertices)
  * `GEN:STAR:<N>` (star graph on $N$ vertices)
  * `GEN:GNP:<N>:<P>:<SEED>` (Erdős–Rényi random graph)
  * `GEN:RMAT:<SCALE>:<EDGE_FACTOR>:<SEED>` (power-law / hub-skewed R-MAT graph)
* `--algo <tric | step1_id | step1 | step2 | step3 | brute>`: Algorithm variant to execute.
* `--buf-mb <MB>`: Maximum communication buffer size in megabytes for `step3` (default: `4`).

---

## Verification

Run the automated verification suite to check exact triangle counts against the $O(V^3)$ brute-force oracle (`--random20`, 160 runs across processor counts and random graphs) and known SNAP dataset ground truths (`--snap`):

```bash
# Verify against brute-force oracle on 20 random graphs
python3 scripts/verify.py --algo step3 --random20

# Verify on SNAP benchmark datasets
python3 scripts/verify.py --algo step3 --snap
```

---

## Benchmarking

### 1. Main Scaling & Communication Sweep (`results_main`)
```bash
python3 scripts/benchmark.py \
  --algos tric step1_id step1 step2 step3 \
  --procs 1 2 4 \
  --buf-mb 4 \
  --trials 3 \
  --out-dir evidence/results_main
```

### 2. Bounded-Memory & Hub-Skew Sweep (`results_mem`)
```bash
python3 scripts/benchmark.py \
  --algos tric step1 step2 step3 \
  --datasets datasets/soc-Slashdot0811.txt GEN:RMAT:15:16:42 \
  --procs 1 2 4 \
  --buf-mb 1 4 16 \
  --trials 3 \
  --out-dir evidence/results_mem
```

---

## Experimental Environment & Evidence

* **Host Hardware:** 4 cores / 8 threads (Intel Core i7-7820HQ), 8 GB RAM visible to WSL2, running a 4-container Alpine MPICH Docker cluster.
* **Results & Provenance:** See [`evidence/README.md`](evidence/README.md) for session separation rules, commit binding (`evidence/COMMIT.txt`), verification outputs, and CSV summaries.
