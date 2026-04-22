# Paper Structure

## 1. Introduction

- Defines pulse-to-pulse incremental deinterleaving.
- Explains why batch processing delays emitter reaction time.

## 2. Related Work And Contribution

- Reviews PRI histogram methods, clustering methods, ART methods, and recent deep learning work.
- States the paper contribution as a comparison of three pulse-to-pulse incremental methods:
  - incremental DBSCAN
  - leader
  - fuzzy ART

## 3. Algorithms For Pulse-To-Pulse Deinterleaving

### 3.1 Incremental DBSCAN

- One range query for each new pulse.
- Three cases: noise, create new cluster, attach to existing cluster.
- Uses `min_pts = 6` and `eps`.

### 3.2 Incremental Leader Algorithm

- Assigns a pulse to the closest cluster center if within `eps`.
- Updates centers by exponential averaging with `alpha = 0.2`.
- Rejects short-lived small clusters with fewer than six pulses after `50 ms`.

### 3.3 Incremental Fuzzy ART

- Normalizes features to `[0, 1]`.
- Uses complement coding, category choice, and vigilance test.
- Uses `choice parameter = 0.01`, learning rate `0.1`, and fast-commit for new categories.
- Also rejects small short-lived clusters after `50 ms`.

## 4. Performance Evaluation

### 4.1 Simulated Data For Evaluation

- Uses simulated PDW scenes with complex emitters, scan behavior, agility, jitter, missing pulses, and false alarms.
- States `4000` scenes with `100 ms` duration.
- Receiver bandwidth is `2.5 GHz`, center frequency is randomized between `0` and `20 GHz`.
- Up to `9` interleaved emitters per scene.
- FAR varies from `100` to `50,000` FA pulses per second.

### 4.2 Evaluation Metric

- Uses adjusted Rand index.
- Introduces a balanced ARI so each emitter contributes equally.

## 5. Results

### 5.1 Incremental Versus Nonincremental

- Compares OPTICS, HDBSCAN, DBSCAN against the three incremental methods for RF and PW.

### 5.2 Incremental RF And PW

- Compares robustness under FAR `100`, `1000`, `10,000`, `50,000`.

### 5.3 Incremental AOA And PW

- Repeats the FAR comparison with AOA replacing RF.

### 5.4 Reaction Time

- Gives a theoretical comparison for `1 kHz`, `10 kHz`, `100 kHz`.

### 5.5 Parameter Robustness

- Sweeps DBSCAN `eps`, leader `eps`, and FART vigilance.

### 5.6 Runtime Comparison

- Compares average processing time for one new pulse.

## 6. Conclusion

- Claims pulse-to-pulse incremental deinterleaving can approach nonincremental quality while offering much faster reaction time.
