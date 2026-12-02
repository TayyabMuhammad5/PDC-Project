# DiTriC: Distributed Triangle Counting in MPI

C++17 / MPI implementation of **DiTriC** (Distributed Triangle Counting) alongside the **TriC-lite** baseline (`tric`), featuring degree-based vertex relabeling (`step1`), wedge-grouped target deduplication and prefix trimming (`step2`), and bounded-memory superstep batching (`step3`, $B_{\max}$).

---

## 1. Dependencies

### Core Build & Runtime
* **MPI Implementation:** MPICH 4.x (or OpenMPI) with `mpicxx` and `mpirun`
* **C++ Compiler:** GCC `g++` supporting the **C++17** standard (`-std=c++17`)
* **Build Tool:** GNU `make`
* **Container Environment (Optional):** Docker & Docker Compose (tested on a 4-container Alpine Linux MPICH cluster)

### Verification & Benchmarking Harness
* **Python:** Python 3.8+ (standard library only; no external `pip` packages required for `scripts/verify.py` or `scripts/benchmark.py`)

---

## 2. Compiler & Version

* **Language Standard:** C++17 (`-std=c++17`)
* **Compiler Wrapper:** `mpicxx` backed by GCC `g++` (Alpine Linux MPICH container environment)
* **Optimization & Warning Flags:** `-O3 -std=c++17 -Wall -Wextra`

Check your local compiler and MPI versions with:
```bash
mpicxx --version
mpirun --version
```

---

## 3. Compilation Commands

Build the `./tc_mpi` binary from the project root:

```bash
# Clean full rebuild
make -B

# Standard incremental build
make

# Remove compiled binary
make clean
```

This compiles `src/main.cpp`, `src/dist_csr.cpp`, `src/test_utils.cpp`, `src/tric_lite.cpp`, and `src/ditric.cpp` into `./tc_mpi`.

---

## 4. Execution Instructions

### Single-Command MPI Execution
```bash
mpirun -np 4 ./tc_mpi --graph datasets/soc-Slashdot0811.txt --algo step3 --buf-mb 4
```

### Supported CLI Flags
* `--graph <path | spec>`: Path to an edge-list `.txt` file, `MOCK_K4`, or a built-in synthetic graph generator:
  * `GEN:KN:<N>` — Complete graph $K_N$
  * `GEN:STAR:<N>` — Star graph on $N$ vertices
  * `GEN:GNP:<N>:<P>:<SEED>` — Erdős–Rényi random graph
  * `GEN:RMAT:<SCALE>:<EDGE_FACTOR>:<SEED>` — Power-law / hub-skewed R-MAT graph
* `--algo <tric | step1_id | step1 | step2 | step3 | brute>`:
  * `tric`: TriC-lite baseline (unbounded open-wedge exchange)
  * `step1_id`: Directed acyclic orientation ($u \prec v$ by original vertex ID)
  * `step1`: Degree-ordered acyclic orientation ($u \prec v$ by degree, breaking ties by ID)
  * `step2`: Wedge-grouped target deduplication + prefix trimming
  * `step3`: Bounded-buffer superstep batching (`--buf-mb`)
  * `brute`: Sequential $O(V^3)$ brute-force oracle (for small graphs)
* `--buf-mb <MB>`: Soft communication buffer cap $B_{\max}$ in megabytes for `step3` (default: `4`).

### Automated Verification & Benchmarking
```bash
# Verify against brute-force oracle on 20 random graphs (160 runs across P={1,2,4,8})
python3 scripts/verify.py --algo step3 --random20

# Verify on all 8 SNAP benchmark datasets
python3 scripts/verify.py --algo step3 --snap

# Run controlled 3-trial benchmark sweep
python3 scripts/benchmark.py \
  --algos tric step1_id step1 step2 step3 \
  --procs 1 2 4 \
  --buf-mb 4 \
  --trials 3 \
  --out-dir evidence/results_main
```

---

## 5. Input Format

Input graph files (`.txt`, placed in `datasets/`) use the standard **SNAP plain-text edge-list format**:
* **Comments:** Lines beginning with `#` are ignored as metadata/comments.
* **Edges:** Each non-comment line contains two whitespace-separated integer vertex IDs:
  ```text
  # Undirected graph: example
  # Nodes: 4 Edges: 6
  0 1
  0 2
  0 3
  1 2
  1 3
  2 3
  ```
* **Graph Normalization:** The loader treats edges as **undirected and unweighted**, strips self-loops ($u = v$), deduplicates parallel edges, and maps arbitrary non-contiguous vertex IDs into a dense $0 \dots V-1$ Distributed CSR representation.

---

## 6. Expected Output

### `./tc_mpi` Standard Output
Running `./tc_mpi` prints a structured summary line containing graph dimensions, exact triangle count, kernel wall-clock time, communication volume, barrier share, and peak RSS:

```text
[RESULT] algo=step3 P=4 V=77360 E=469180 T=551724 kernel_ms=... comm_bytes=... barrier_share=... max_rss_kb=...
```
*(Exact metric values vary by dataset, rank count `P`, and hardware; for `MOCK_K4`, the deterministic output is `V=4`, `E=6`, and `T=4`.)*

### `scripts/verify.py` Standard Output
When all test cases match ground truth (`MOCK_K4`, random graphs, or SNAP datasets), the verification harness concludes with:

```text
[PASS] MOCK_K4 algo=step3 P=8 relabel=True -> V=4 (exp 4), E=6 (2|E|=12 vs exp 12), T=4 (exp 4)
[INFO] random20 vs brute-force oracle: 160 runs checked
[SUMMARY] failures=0
```

---

## Repository Structure

```text
.
├── include/        # C++17 headers (Distributed CSR, partitioning, algorithm declarations)
├── src/            # C++17 / MPI source files (main, dist_csr, tric_lite, ditric, test_utils)
├── scripts/        # Python verification, benchmarking, and analysis scripts
├── datasets/       # SNAP edge-list .txt files (gitignored)
├── evidence/       # Verified logs, commit binding (COMMIT.txt), and benchmark CSVs
└── Makefile        # Build rules (mpicxx -O3 -std=c++17)
```
