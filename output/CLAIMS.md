# Empirical Claims

1. Claim: The best nonincremental method among the compared clustering methods is DBSCAN for the RF and PW experiment.
Type: empirical
Scope: Comparison among OPTICS, HDBSCAN, and DBSCAN in the RF and PW setup.
Source: `output/PAPER.md`, Figure 5 on pages 7-8, "Among these nonincremental approaches, DBSCAN performs best."

2. Claim: The three proposed incremental methods can achieve clustering quality close to the best nonincremental method.
Type: empirical
Scope: RF and PW comparison in Figure 5.
Source: `output/PAPER.md`, page 7, "all three proposed incremental algorithms achieve a similar ARI as the best nonincremental algorithm."

3. Claim: With RF and PW features, all methods handle FAR 1000 well, and incremental leader plus incremental DBSCAN can still tolerate FAR 10,000.
Type: empirical
Scope: Figure 6.
Source: `output/PAPER.md`, page 8, "Figure 6 shows that all algorithms can handle a FAR of 1000 well. Incremental leader and incremental DBSCAN can tolerate even a FAR of 10,000."

4. Claim: With AOA and PW, the proposed deinterleavers achieve ARI values above 0.9 and still work well for FAR 1000.
Type: empirical
Scope: Figure 7.
Source: `output/PAPER.md`, page 9, "the proposed deinterleavers achieve ARI values above 0.9 and also work well for an FAR of 1000."

5. Claim: Incremental processing can reduce average reaction time from 50 ms to 6 ms, 0.6 ms, and 0.06 ms for 1 kHz, 10 kHz, and 100 kHz.
Type: empirical
Scope: Table 1 for a 100 ms observation window and a minimum of six pulses.
Source: `output/PAPER.md`, page 9, Table 1.

6. Claim: DBSCAN and the leader method are robust over a wide range of `eps`, while FART is more sensitive to the vigilance parameter.
Type: empirical
Scope: Figure 8 parameter sweeps.
Source: `output/PAPER.md`, page 10, "for DBSCAN and the leader algorithm good results can be achieved with a wide range of eps values. However, FART proves to be comparably sensitive."

7. Claim: Leader is the fastest incremental method in the runtime comparison, and incremental DBSCAN is competitive only for low pulse densities.
Type: empirical
Scope: Figure 9 and runtime discussion.
Source: `output/PAPER.md`, page 10, "The fastest implementations are the leader ... and incremental DBSCAN algorithms (for low pulse densities only)."

# Conceptual Claims

1. Claim: Pulse-to-pulse incremental deinterleaving allows an ES system to react to new emitters before the batch observation window ends.
Type: conceptual
Scope: Motivation for incremental processing.
Source: `output/PAPER.md`, pages 1-2, introduction around Figure 1.

2. Claim: The proposed incremental DBSCAN intentionally relaxes exact equivalence to offline DBSCAN to gain much lower complexity.
Type: conceptual
Scope: Algorithm design argument.
Source: `output/PAPER.md`, page 3, "may output slightly deviating results from the original DBSCAN, but has much lower complexity."

3. Claim: The leader algorithm is especially suited for embedded implementation because it stores only cluster-level state rather than full pulse history.
Type: conceptual
Scope: Complexity and implementation argument.
Source: `output/PAPER.md`, page 4, "It only keeps track of the clusters and stores for each cluster: its center, a pulse counter, and the TOA of the most recent pulse."

4. Claim: Fuzzy ART is naturally compatible with incremental clustering because it processes data sequentially and can add categories dynamically.
Type: conceptual
Scope: Choice of FART as an incremental method.
Source: `output/PAPER.md`, pages 4-5, ART section.

5. Claim: Balanced ARI is needed because ordinary ARI would let high-PRF emitters dominate the result.
Type: conceptual
Scope: Metric design.
Source: `output/PAPER.md`, pages 6-7, evaluation metric section.
