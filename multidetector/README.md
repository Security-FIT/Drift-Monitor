# Multi-detector Drift Monitor pipeline

Automation for running the Drift Monitor validation protocol on each detector under **identical
conditions**, so results are directly comparable. The agreed set is a 2×2
design (XLSR-300M + FF; pooling MHFA/AASIST × training data 2019/ASVspoof5) —
four rows in `detectors.tsv`. Pilot detector: **FF_MHFA_2019**.

One command per detector submits the whole dependency chain on Metacentrum:

```
./drive_detector.sh FF_MHFA_2019
```

## Files

| File | Role |
|---|---|
| `detectors.tsv` | Manifest — one row per detector (model flags + checkpoint + in-domain set). Single source of truth. |
| `md_env.sh` | Resolves a detector's row and exports model flags + namespaced paths + the fixed eval matrix. Sourced by everything. |
| `md_reference.sh` | **Stage 1** (PBS, GPU) — build real/fake references → `drift_profiles/<name>/`. |
| `md_eval.sh` | **Stage 2** (PBS, GPU) — eval on ONE dataset; records the eval-profile path. One job per dataset. |
| `md_analysis.sh` | **Stages 3–6** (PBS, CPU) — per-cluster, per-attack, bootstrap CI, deployment simulator. |
| `drive_detector.sh` | Login-node orchestrator — submits the chain with `qsub -W depend`. |

## What "identical conditions" means here

Fixed for every detector: real/fake references from the
detector's own training set, 95th-percentile per-cluster thresholds, the **same
4 eval datasets**, bootstrap seed 42, augmentation off. Everything is keyed by
the manifest `name`, so detectors never overwrite each other.

Eval matrix (set in `md_env.sh`) — the **same 3 datasets for every detector**;
the in-domain role rotates by training data (`INDOMAIN_LABEL`):

| Label | Dataset | Role |
|---|---|---|
| `2019eval` | ASVspoof2019 LA eval | in-domain for 2019-trained, OOD for ASVspoof5-trained |
| `ASVspoof5` | ASVspoof5 eval | in-domain for ASVspoof5-trained, OOD for 2019-trained |
| `InTheWild` | In-the-Wild | out-of-domain for all four |

## Prerequisites

1. **Code change applied:** `trainers/BaseFFTrainer.py` reads `DRIFT_PROFILES_DIR`
   from the environment (done — enables per-detector namespacing).
2. Code synced to `STORAGE_BASE` on Metacentrum (default
   `/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring`), including this
   `multidetector/` folder.
3. Checkpoint listed in `detectors.tsv` present in the project dir.
4. Conda env `diff_detection` available at the path used by the scripts.

## Run

```bash
# on skirit, inside .../Drift_monitoring/multidetector/
chmod +x *.sh          # first time only
./drive_detector.sh FF_MHFA_2019
qstat -u $USER         # watch the 5 jobs (1 ref, 3 eval, 1 analysis)
```

If brno2 is full, redirect storage:

```bash
STORAGE_BASE=/storage/praha2-natur/home/xproke14/PP1/detectors/Drift_monitoring ./drive_detector.sh FF_MHFA
```

## Outputs (per detector)

```
drift_profiles/<name>/reference_{bonafide,spoof,all}.npz
drift_analysis/<name>/
  profile_<label>.path                 # eval-profile locations (used to chain stages)
  <ts>_<subtitle>_<dataset>/           # per eval: eval_profile, summary.json, t-SNE/UMAP
  per_cluster_<ts>/                    # scatter, density, category_counts, *_results.json
  per_attack_eer_<ts>/                 # Wasserstein-vs-EER scatter + correlations
  bootstrap_ci_<ts>/                   # ci_auroc.png
  simulator_<ts>/                      # zone rates, per-class breakdown, deployment overview
```

These map 1:1 to the paper/presentation figures.

## Filling the paper tables

- **Table A (EER / AUROC):** EER from each `summary.json`; AUROC from
  `bootstrap_ci_<ts>/` (real-vs-fake by distance from the genuine cloud).
- **Table B (trust / alert / critical):** from `simulator_<ts>/simulator_summary.{json,md}`.

## Adding a detector

Append a TAB-separated row to `detectors.tsv`, then `./drive_detector.sh <name>`.
Nothing else changes — the procedure is identical, which is the whole point.

## Caveats

- **Reference source is hardcoded** to the ASVspoof2019 LA train set
  (`get_drift_dataloaders` in `common.py`). Correct for 2019-trained detectors
  (FF_MHFA). A detector trained on other data needs that generalised first, and
  its `known_attacks` column updated.
- **In-the-Wild has no per-attack systems**, so it is excluded from stage 4
  (per-attack EER) by design; it still appears in stages 3, 5, 6.
- FF_MHFA had earlier results without In-the-Wild and with the legacy 3-mode
  reference; this pipeline re-runs it cleanly so it shares the exact conditions
  of the other detectors.
