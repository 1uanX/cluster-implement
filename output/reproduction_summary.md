# Reproduction Summary

- Evaluation scenes per main figure: `4`
- Runtime scenes: `8`
- Dataset splits: train `16`, val `4`, test `4`
- Figure 5 best nonincremental score: `DBSCAN = 0.80`
- Figure 5 best incremental score: `Incremental DBSCAN = 0.77`
- Figure 6 RF+PW at FAR=1000: `DBSCAN = 0.91`, `FART = 0.86`, `Leader = 0.89`, `Incremental DBSCAN = 0.88`
- Figure 7 AOA+PW at FAR=100: `DBSCAN = 0.89`, `FART = 0.72`, `Leader = 0.83`, `Incremental DBSCAN = 0.86`

## Delivered artifacts

- 80-template emitter library
- Scene simulator with FA pulses, jitter, PRI agility, RF agility, PW agility, and AOA scan behavior
- Six reproduced methods: DBSCAN, HDBSCAN, OPTICS, incremental DBSCAN, leader, FART
- Train/validation/test splits for later model training and validation
- Figure-style outputs for the paper's main experiments
