# AGE-Net

AGE-Net predicts the bulk modulus (K) and shear modulus (G) of a crystal from a CIF file. Both are Voigt–Reuss–Hill averages in GPa.

## Installation

```sh
conda env create -f environment.yml
conda activate agenet-paper
python -m agenet.check
```

## Prediction

List material IDs in the `material_id` column of `materials.csv` and place each `<material_id>.cif` in `cifs/`.

```sh
python -m agenet.predict --input-csv materials.csv --cif-dir cifs
```

Read `pred_K_GPa` and `pred_G_GPa` in `outputs/predictions.csv`. To run the supplied test set on CPU, use `python -m agenet.predict --device cpu`.

## Training

Each model trains on 9,459 Li-free and 536 Li-containing crystals from the Materials Project. Separate sets of 115 Li-containing crystals each serve for validation and testing. The [split protocol](results/README.md#data-split) describes how the reference K and G labels were used to balance the partitions.

```sh
python -m agenet.train --property K
python -m agenet.train --property G
```

K uses scalar bond angles (θ/π). G uses five pairs of Fourier features, sin(2πnθ) and cos(2πnθ), with θ in radians and n = 1, …, 5.

## Reproducing the results

The [per-structure predictions](results/predictions.csv) cover five initialisation seeds on the same [fixed split](data/splits/). They include AGE-Net, CGCNN, ALIGNN and the ablation studies. The [weights](checkpoints/) and [inference example](outputs/test_B_predictions.csv) are for AGE-Net seed 42.

The [split and metric checks](results/README.md) run without retraining.

```sh
python data/replay_split.py
python results/summarize.py
```

## Acknowledgement

The crystal-graph convolution and data loading code are adapted from [CGCNN](https://github.com/txie-93/cgcnn) under its [MIT license](LICENSE_CGCNN).
