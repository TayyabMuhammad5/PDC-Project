# Experimental & Verification Evidence

## Provenance & Session Separation
All benchmark folders below were recorded on a 4-core / 8-thread Intel Core i7-7820HQ host (8 GB RAM visible to WSL2) running a 4-container Alpine MPICH Docker cluster. Because background OS/WSL2 load varies across sessions, **do not compare wall-clock runtimes across sessions**:

- **Baseline Session (`baseline_single/`, `baseline_cluster/`, `baseline_single.log`, `baseline_cluster.log`)**: Initial single-node and 4-container cluster runs establishing baseline TriC-lite fidelity (`--algo tric`). Use these strictly for baseline fidelity validation.
- **Main Scaling & Comparison Session (`results_main/`)**: Controlled 3-trial sweep across `tric`, `step1_id`, `step1`, `step2`, and `step3` (`--buf-mb 4`) on all 8 SNAP graphs for $P \in \{1, 2, 4\}$. All algorithmic improvement comparisons (speedup, communication volume reduction, RSS reduction) are computed strictly within this session.
- **Memory & Hub-Skew Sweep (`results_mem/`)**: Controlled 3-trial sweep comparing `tric`, `step1`, `step2`, and `step3` (`--buf-mb 1 4 16`) on `soc-Slashdot0811` and `GEN:RMAT:15:16:42` for $P \in \{1, 2, 4\}$.

## Verification Logs & Commit Binding
- **`COMMIT.txt`**: Exact Git commit hash (`git rev-parse HEAD`) tied to the final C++ implementation and verification logs.
- **SNAP Dataset Verification (`failures=0` across all 8 SNAP graphs)**:
  - `verify_tric_snap.txt`
  - `verify_step1_id_snap.txt`
  - `verify_step1_snap.txt`
  - `verify_step2_snap.log`
  - `verify_step3_snap.log`
- **Random-20 Oracle Verification (`--random20` at `COMMIT.txt`, `failures=0` across 20 random graphs)**:
  - `verify_tric_random20.log`
  - `verify_step1_id_random20.log`
  - `verify_step1_random20.log`
  - `verify_step2_random20.log`
  - `verify_step3_random20.log`
