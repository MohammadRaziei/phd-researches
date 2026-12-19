# Results

Every table is copied from a file in `../results/` (named under each table). Success means the correct number of targets and all angles within the stated tolerance; "IMAT / OMP" are the two candidate generators with the same refinement and order rule. Runs per cell: 150 to 300 for the array (E02 to E10), 60 for RIS (E11, E12, E13 part A), 100 for E13 part B. A difference below about 5 points is within sampling noise.

## 1. Refinement solvers (E02), K = 3, M = 25, runs with a correct support

`legacy_refine_compare.txt`, angle RMSE in degrees (RIS not involved).

| SNR | on-grid IMAT | DL-IMAT x20 | diag. pseudo-Newton | Gauss-Newton | LM | BFGS |
|---|---|---|---|---|---|---|
| 10 dB | 0.817 | 0.489 | 0.472 | 0.476 | 0.476 | 0.476 |
| 20 dB | 0.721 | 0.252 | 0.164 | 0.159 | 0.159 | 0.159 |

At 20 dB the refinement times are 20.5 ms (DL-IMAT), 0.87 ms (diag., 20 iterations), 0.32 ms (GN, 4.1 iterations), 0.43 ms (LM), 1.64 ms (BFGS, 7.4 iterations).

## 2. Order rules without K (E07), success % at 10 dB (IMAT / OMP)

`e07_model_order_validation.txt`, `e07_heldout_F.txt`. "sigma known" is the discrepancy rule given the true noise variance; the others use no sigma. gamma = 1.

| Config | sigma known | BIC | EBIC | V1 | V2 |
|---|---|---|---|---|---|
| A: M=25, K=3, G=90 | 98 / 99 | 52 / 44 | 91 / 92 | 98 / 99 | 92 / 92 |
| B: M=16, K=3, G=90 | 83 / 96 | 14 / 2 | 64 / 64 | 80 / 92 | 83 / 96 |
| C: M=32, K=5, G=180 | 99 / 99 | 56 / 42 | 92 / 92 | 99 / 98 | 93 / 92 |
| D: M=25, K=3, G=45 | 99 / 99 | 65 / 44 | 92 / 88 | 97 / 97 | 90 / 86 |
| E: M=25, K=3, 8-deg pair | 98 / 98 | 60 / 38 | 96 / 94 | 100 / 100 | 94 / 92 |
| F: M=20, K=4 (held out, new seed) | 98 / 98 | 35 / 12 | 87 / 80 | 96 / 95 | 98 / 98 |

At 5 dB V1 under-detects (mean K_hat 1.8 to 2.7 in B, C, F) and V2 is the best sigma-free rule in B, C and F (for example F: 58 / 62 %, C: 77 / 88 %).

## 3. Close targets (E08), 15 dB, M = 25, K = 3 (one far target plus a pair)

`e08_close_targets.txt`. Success tolerance min(4, separation / 2) deg. V2 uses gamma = 1.

| Pair separation | K known | sigma known | V2 |
|---|---|---|---|
| 8 deg | 100 / 100 | 98 / 98 | 93 / 89 |
| 6 deg (Rayleigh limit) | 100 / 100 | 98 / 98 | 98 / 90 |
| 5 deg | 100 / 100 | 98 / 98 | 96 / 90 |
| 4 deg | 98 / 98 | 96 / 96 | 94 / 88 |
| 3 deg | 94 / 88 | 83 / 81 | 86 / 77 |

At 10 dB the 3-degree pair gives 76 / 68 % (K known) and 64 / 60 % (V2); the 4-degree pair 88 / 87 % and 84 / 82 %.

## 4. IMAT vs OMP under V2: artifact test and calibration (E09, E10)

`e09_candidate_list_artifact.txt`: IMAT produced 12 candidates in every run; capping both candidate lists at 4, 6, 8 or 12, or cutting OMP to IMAT's length, changed no cell.

`e10_gamma_sweep.txt`, 10 dB, success % (IMAT / OMP):

| Config | gamma = 1 | gamma = 1.5 | best gamma (optimistic) |
|---|---|---|---|
| far targets | 94 / 94 | 96 / 98 | 98 / 100 (gamma 3) |
| pair 6 deg | 96 / 92 | 98 / 96 | 99 / 99 (gamma 3) |
| pair 4 deg | 84 / 82 | 84 / 83 | 84 / 84 (gamma 1 / 2) |
| pair 3 deg | 64 / 62 | 63 / 63 | 64 / 63 (gamma 1 / 1.5) |

At 15 dB the best-gamma values are 100 / 100, 100 / 100, 98 / 98, 86 / 83. gamma = 3 merges close pairs (mean K_hat 2.6 to 2.8 for the 3 and 4-degree pairs at 10 dB).

## 5. Compressive RIS (E11), V2 with gamma = 1.5, success % (IMAT / OMP)

`e11_ris_compressive_T{48,32,24}.txt`. N = 64, SNR per measurement, 60 runs, tolerance 1 deg, targets at least 8 deg apart.

| T | K | 10 dB | 15 dB | K known (10 / 15 dB) |
|---|---|---|---|---|
| 48 | 4 | 98 / 95 | 97 / 92 | 100 / 100 ; 100 / 100 |
| 48 | 7 | 93 / 92 | 97 / 93 | 95 / 100 ; 100 / 100 |
| 48 | 10 | 47 / 63 | 80 / 87 | 47 / 72 ; 80 / 88 |
| 32 | 4 | 100 / 100 | 100 / 93 | 100 / 100 ; 100 / 98 |
| 32 | 7 | 50 / 67 | 68 / 77 | 52 / 70 ; 68 / 87 |
| 32 | 10 | 2 / 0 | 10 / 22 | 7 / 13 ; 10 / 23 |
| 24 | 4 | 85 / 90 | 90 / 90 | 85 / 95 ; 90 / 93 |
| 24 | 7 | 3 / 2 | 17 / 42 | 13 / 22 ; 17 / 42 |
| 24 | 10 | 0 / 0 | 0 / 0 | 0 / 0 ; 3 / 0 |

Candidate-generation time for K = 7 (no refinement, this machine): IMAT 1.13 to 1.88 ms, OMP 0.33 to 0.56 ms, a ratio of about 3.4.

`e12_imat_tuning.txt`, K known, success % (60 runs):

| Cell (T, K, SNR) | OMP | IMAT 85 it. (alpha 0.05) | IMAT 400 it. (alpha 0.01) |
|---|---|---|---|
| (48, 10, 10 dB) | 80 | 53 | 80 |
| (48, 10, 15 dB) | 87 | 75 | 95 |
| (32, 7, 15 dB) | 93 | 67 | 82 |

## 6. Beamforming level (E13)

`e13_beamforming_eval.txt`. Part A: RIS phase alignment from the reconstructed channel, 15 dB per measurement, 60 runs, mean gain relative to ideal alignment (1 = 0 dB).

| T, K | random phase | genie angles | IMAT V2 | OMP V2 | IMAT V2, snapped to 1-deg grid | IMAT V2, 2-bit phases |
|---|---|---|---|---|---|---|
| 48, 4 | 1.9 % | 99.8 % | 99.6 % | 99.6 % | 94.2 % | 81.6 % |
| 48, 7 | 2.0 % | 99.5 % | 99.2 % | 99.1 % | 93.6 % | 80.8 % |
| 48, 10 | 2.0 % | 99.2 % | 98.1 % | 98.3 % | 92.7 % | 80.7 % |
| 32, 7 | 1.9 % | 99.3 % | 94.8 % | 98.6 % | 88.8 % | 76.7 % |

Median loss of the IMAT V2 configuration is 0.01 to 0.07 dB (p10: 0.03 to 0.28 dB). Two-bit phase quantisation costs about 0.9 dB for every row, including the genie.

Part B (array LCMV, M = 25, 100 runs): for the far targets the mean output-SNR ratio to the genie beamformer is 98.8 to 99.6 % (IMAT V2) and 98.2 to 98.8 % when snapped to the 2-degree grid. The 4-degree-pair rows are not meaningful as loss measures (true angles on the grid; ratios above 100 %).

## 7. Negative and superseded results (legacy)

- **E04** (`legacy_kfree_compare.txt`): median-based sigma estimate. sigma_hat / sigma = 1.4 (0 dB) to 5.2 (20 dB); success 0 to 61 %. With the true sigma but the stopping test on the on-grid residual: 91 % at 5 dB, 59 / 60 % at 15 dB, 0 % at 20 dB (mean K_hat 7.5 / 5.3).
- **E03** (`legacy_support_compare.txt`): K was given to IMAT through peak picking; not a valid K-free comparison.
- **E05, E06** (`legacy_kfree_v2.txt`, `legacy_kfree_v3.txt`): config A only; superseded by E07, kept because they show the order of discoveries (refine-then-test, then extended BIC).
