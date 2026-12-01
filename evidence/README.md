# Experimental & Verification Evidence

## Hardware & Cluster Environment
- **Host Hardware:** 4 cores / 8 threads (Intel Core i7-7820HQ @ 2.90 GHz), 8 GB RAM visible to WSL2.
- **Cluster Topology:** 4-container Alpine Linux MPICH Docker cluster (`master`, `worker-1`, `worker-2`, `worker-3`), 1 rank per container for benchmarks (`P ∈ {1, 2, 4}`); correctness runs also use `P=8` (2 ranks per container).
- **Note on `environment.txt`:** Alpine Linux containers do not include GNU coreutils `nproc`, so `environment.txt` logs `nproc: not found`; the verified physical allocation is 4 cores / 8 threads (i7-7820HQ) with 8 GB RAM visible to WSL2.

## Provenance & Strict Session Separation
- **Code Freeze Proof:** Last change to `src/`: `081c280` (`2026-11-29 22:46:10 +0500`). All benchmark CSVs and all 10 verification logs (`--snap` and `--random20`) were executed against this exact compiled `src/` tree; the final documentation and evidence commit is recorded in `COMMIT.txt`.
- **Session Isolation Rule:** Because background OS/WSL2 load varies across recording sessions, **never compare wall-clock runtimes across different session folders**:

1. **Baseline Fidelity Session (`baseline_single/`, `baseline_cluster/`, `baseline_single.log`, `baseline_cluster.log`):**
   - Initial single-node (`baseline_single`) and 4-container cluster (`baseline_cluster`) runs establishing baseline TriC-lite (`--algo tric`) fidelity and MPI correctness.
   - **Rule:** Use these exclusively for baseline fidelity validation; do not compare their wall-clock runtimes against `results_main` or `results_mem`.
2. **Main Scaling & Algorithmic Comparison Session (`results_main/`):**
   - Controlled 3-trial sweep across all 5 algorithms (`tric`, `step1_id`, `step1`, `step2`, `step3` with `--buf-mb 4`) on all 8 SNAP graphs for `P ∈ {1, 2, 4}`.
   - **Rule:** Compute all relative runtime speedups, MPI communication volume reductions, and peak RSS comparisons across algorithms exclusively within `results_main/`.
3. **Bounded-Memory & Hub-Skew Sweep (`results_mem/`):**
   - Controlled 3-trial sweep comparing `tric`, `step1`, `step2`, and `step3` across buffer caps `--buf-mb 1 4 16` on `soc-Slashdot0811` and `GEN:RMAT:15:16:42` for `P ∈ {1, 2, 4}`.
   - **Rule:** Compute all buffer-cap (`B_max`) memory bounding and superstep batching comparisons exclusively within `results_mem/`.

## Verification Logs & Commit Binding
- **`COMMIT.txt`:** Exact Git commit hash (`git rev-parse HEAD`) of the final pushed repository state.
- **SNAP Dataset Verification (`failures=0` across all 8 SNAP graphs, 96 PASS per algorithm):**
  - `verify_tric_snap.txt`
  - `verify_step1_id_snap.txt`
  - `verify_step1_snap.txt`
  - `verify_step2_snap.log`
  - `verify_step3_snap.log`
- **Random-20 Oracle Verification (`--random20`, `failures=0` across 20 random graphs / 160 runs each):**
  - `verify_tric_random20.log`
  - `verify_step1_id_random20.log`
  - `verify_step1_random20.log`
  - `verify_step2_random20.log`
  - `verify_step3_random20.log`
