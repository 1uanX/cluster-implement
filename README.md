# Incremental Deinterleaving Reproduction

This workspace reconstructs the paper `Incremental Deinterleaving of Radar Emitters` with a runnable simulator, six reproduced methods, and train/validation/test scene splits.

## What is included

- Paper text extraction: `output/PAPER.md`
- Paper structure notes: `output/PAPER_STRUCTURE.md`
- Traceable claims list: `output/CLAIMS.md`
- Reconstruction notes and approximation boundaries: `output/RECONSTRUCTION_NOTES.md`
- Scene simulator and dataset builder: `repro_dataset.py`
- Method implementations and balanced ARI metric: `repro_methods.py`
- End-to-end experiment runner: `run_repro.py`
- Output figures and summary: `output/figures/`, `output/reproduction_summary.md`, `output/reproduction_report.json`

## Reproduced methods

- Nonincremental DBSCAN
- Nonincremental HDBSCAN
- Nonincremental OPTICS
- Incremental DBSCAN
- Incremental leader
- Incremental fuzzy ART

## Data artifacts

- Emitter library: `artifacts/emitter_library.json`
- Dataset splits: `artifacts/datasets/incremental_deinterleaving_repro_v1`

## Run

```powershell
cd D:\keyan\research-units-pipeline-skills-main\workspaces\incremental-deinterleaving-repro
E:\anaconda3\envs\tdc_env\python.exe run_repro.py --scene-count 8 --runtime-scenes 12
```

For a faster smoke run:

```powershell
E:\anaconda3\envs\tdc_env\python.exe run_repro.py --scene-count 2 --runtime-scenes 4 --train-count 8 --val-count 2 --test-count 2
```
