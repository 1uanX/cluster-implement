# Save Guide

This workspace is ready to be saved as a versioned project.

## Default save behavior

- Code, notes, figures, and summary files are ready to commit directly.
- The generated dataset directory under `artifacts/datasets/` is ignored by default.
- This keeps the saved version lighter and makes Git usage easier.

## What is already worth saving

- `README.md`
- `repro_dataset.py`
- `repro_methods.py`
- `run_repro.py`
- `requirements.txt`
- `output/PAPER.md`
- `output/PAPER_STRUCTURE.md`
- `output/CLAIMS.md`
- `output/RECONSTRUCTION_NOTES.md`
- `output/reproduction_summary.md`
- `output/reproduction_report.json`
- `output/figures/`
- `artifacts/emitter_library.json`

## If you want to keep the generated datasets too

Two options are reasonable:

1. Keep them only locally.
2. Remove the `artifacts/datasets/` line from `.gitignore` and commit them on purpose.

For most cases, option 1 is the better default.

## Local save commands

```powershell
cd D:\keyan\research-units-pipeline-skills-main\workspaces\incremental-deinterleaving-repro
git init -b main
git add .
git commit -m "Initial reproduction snapshot for incremental deinterleaving paper"
```

## Push to GitHub later

```powershell
git remote add origin 你的仓库地址
git push -u origin main
```
