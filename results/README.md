# Reproducing the comparisons

Run the two commands below from the repository root. Both checks use the supplied files without training or changing the splits.

## Data split

```sh
python data/replay_split.py
```

The [original pool order](../data/li_pool_order.csv) lists the 536 earlier training crystals followed by the 230 earlier test crystals. All 766 Materials Project IDs were distinct. After pooling and repartitioning, 161 of the earlier test crystals entered training, 31 entered validation and 38 entered testing.

The new split was fixed on 12 May 2026 before the five-seed comparison. All five runs used the same 536 training, 115 validation and 115 test crystals. Checkpoint and angle-encoding selection used the validation set.

The [split script](../data/replay_split.py) restores the original order and samples 50,000 partitions with NumPy seed 20260512. It uses **reference K and G values** to balance the sets. Model predictions and prediction errors do not enter the search.

For each candidate, both validation and test sets must cover at least six of the seven crystal systems. Each must contain at least three crystals with G ≥ 27 GPa, K ≥ 150 GPa and G/K < 0.5, and at least four meeting the same modulus thresholds with G/K < 0.6. The first group counts towards the second.

For each of these two sets, the score sums three differences from the full pool.

- Absolute differences in the fractions satisfying the four individual thresholds (G ≥ 27, K ≥ 150, G/K < 0.5, G/K < 0.6) and the two combined criteria above, weighted by 2, 4, 2, 2, 12 and 12, respectively.
- For K, G, G/K, band gap, energy above the convex hull and number of sites, the mean absolute difference at the 10th, 25th, 50th, 75th and 90th percentiles divided by the full-pool sample standard deviation of that variable.
- Twice the sum of absolute differences in crystal-system fractions.

Of 50,000 draws, 14,161 met the constraints. Draw 12,252 (one-based) minimised the combined score (1.375997). The script repeats the search and checks all 766 IDs and their order against the [released splits](../data/splits/).

## Five-seed results

```sh
python results/summarize.py
```

The [prediction file](predictions.csv) gives one target and prediction per material, modulus, run and evaluation split. Both values are log₁₀ of the modulus in GPa. Each comparison uses seeds 6, 42, 107, 301 and 1006 on the same split. The script checks material IDs and targets, computes R² and MAE in log space, and computes MAE in GPa after back-transforming each target and prediction. It reports the mean and sample standard deviation across seeds.

| Experiment in the CSV | Evaluation | Results |
| --- | --- | --- |
| `main` | Validation and test | [AGE-Net, CGCNN and ALIGNN](performance.csv) for K and G (Table S2) |
| `angle` and `main` | Validation | [No angles, scalar angles and Fourier orders 1, 3 and 5](angle_validation_r2.csv) |
| `li_only` and `main` | Validation | [Li-only and joint training](joint_validation_r2.csv) for AGE-Net and CGCNN |
| `learning_curve` | Test | Separate AGE-Net runs with 107, 214, 321, 428 or 536 Li-containing training crystals |

The `main` rows supply the selected AGE-Net encodings (scalar for K and five Fourier frequencies for G) and the joint-training references for both ablations. Differences in R² pair runs by seed. For the learning curves, each seed also determines a subsample of the 536 training crystals (`DataFrame.sample(n=n_li, random_state=seed)`). These runs are separate even at 536 crystals.

ALIGNN exported six-decimal log predictions and separately rounded run metrics. The script checks the recalculated values against the archived metrics at their saved precision.

The [weights](../checkpoints/) and [inference example](../outputs/test_B_predictions.csv) correspond to AGE-Net seed 42. Equal-distance neighbours at the 12-neighbour cutoff can change some predictions across environments. To retrain AGE-Net for another seed and evaluate the validation-selected checkpoint, run, for example, `python -m agenet.train --property K --seed 6 --report-tests`.
