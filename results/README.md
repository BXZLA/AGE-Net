# Results

Run both commands from the repository root.

## Data split

```sh
python data/replay_split.py
```

We pooled the earlier Li-containing training and test sets and fixed a new [split](../data/splits/) before the five runs. Of the 766 crystals, 536 were used for training, 115 for validation and 115 for testing. Joint training included 9,459 additional Li-free crystals.

The [script](../data/replay_split.py) restores the [original sample order](../data/li_pool_order.csv) and evaluates 50,000 candidate splits (seed 20260512). It selects the eligible split whose validation and test sets best match the full pool in reference K and G, G/K, band gap, energy above the convex hull, site count and crystal system. The score excludes model predictions and errors.

## Model comparisons

```sh
python results/summarize.py
```

The script uses [per-structure predictions](predictions.csv) to calculate means and sample standard deviations across seeds 6, 42, 107, 301 and 1006. R² uses log₁₀ moduli. MAE in GPa is calculated after back-transformation.

- [Model performance](performance.csv) — validation and test results for AGE-Net, CGCNN and ALIGNN (Table S2)
- [Angle encoding](angle_validation_r2.csv) — validation R² for no angle input, scalar angles and Fourier encodings with 1, 3 or 5 frequencies
- [Training data](joint_validation_r2.csv) — validation R² for Li-only and joint training

The `learning_curve` rows in `predictions.csv` give test predictions for five training set sizes.
