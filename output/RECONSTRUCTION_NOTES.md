# Reconstruction Notes

## What is reproduced directly

- All six methods that appear in the paper's comparisons:
  - DBSCAN
  - HDBSCAN
  - OPTICS
  - incremental DBSCAN
  - leader
  - fuzzy ART
- The paper's balanced ARI idea.
- The main experiment layout:
  - Figure 5 comparison between incremental and nonincremental methods
  - Figure 6 RF and PW under different FAR values
  - Figure 7 AOA and PW under different FAR values
  - Table 1 reaction-time comparison
  - Figure 8 parameter robustness
  - Figure 9 runtime comparison

## What is approximated

- The paper mentions 80 real-world radar system parameterizations and a 3D theatre simulator, but it does not publish the exact radar library, the exact theatre geometry, or the exact sensor pipeline.
- This reproduction therefore rebuilds an 80-template emitter library with the same kinds of variation the paper names:
  - RF agility
  - PW agility
  - PRI agility
  - scan behavior
  - jitter
  - missing pulses
  - false alarm pulses
- The receiver center frequency randomization and the 2.5 GHz bandwidth are reproduced at a simplified scene-generator level rather than by a full 3D propagation engine.

## Practical interpretation

- The paper is a clustering paper, not a supervised learning paper.
- To make the result usable for later model training and validation, this workspace additionally materializes train/validation/test scene splits.
- Those splits are extra deliverables for reuse; they are not claimed as paper-original supervised training sets.

## Validation status

- The end-to-end pipeline has been executed successfully in a small verified run.
- Outputs generated in the verified run include:
  - `output/reproduction_summary.md`
  - `output/reproduction_report.json`
  - `output/figures/fig5_repro.png`
  - `output/figures/fig6_repro.png`
  - `output/figures/fig7_repro.png`
  - `output/figures/fig8_repro.png`
  - `output/figures/fig9_repro.png`
- Dataset artifacts were also materialized successfully under `artifacts/datasets/incremental_deinterleaving_repro_v1`.
