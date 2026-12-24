# AGE-Net

AGE-Net predicts the Voigt–Reuss–Hill bulk modulus (K) and shear modulus (G) of a crystal from its CIF structure.

## Installation

From the repository root, run:

```sh
conda env create -f environment.yml
conda activate agenet-paper
```

## Prediction

List your structures in `materials.csv` under a `material_id` column. Place each matching `<material_id>.cif` in `cifs/`, then run:

```sh
python -m agenet.predict --input-csv materials.csv --cif-dir cifs
```

Read the predicted moduli from `pred_K_GPa` and `pred_G_GPa` in `outputs/predictions.csv`.

To check the installation and predict the supplied test set on CPU:

```sh
python -m agenet.check
python -m agenet.predict --device cpu
```

On Windows CPU, 14 test structures differed from the [reference predictions](outputs/test_B_predictions.csv) beyond rounding. The largest absolute log10 differences were 0.009738 for K and 0.005159 for G.

## Training and data

Each model trains on 9,459 Li-free and 536 Li-containing Materials Project structures combined. Two Li-containing sets of 115 structures each serve separately for model selection and testing.

```sh
python -m agenet.train --property K
python -m agenet.train --property G
```

The [supplied weights](checkpoints/) use seed 42. The K model (`agenet_scalar`) uses scalar angles. The G model (`agenet_fourier`) uses five Fourier frequencies. See [training settings](agenet/config.py).

The [fixed splits and CIFs](data/splits/) accompany the models. The Li-containing splits were selected for balance from 50,000 candidate partitions (seed 20260512) after pooling the earlier training and test sets.

## Acknowledgement

The crystal-graph convolution and data loading code are adapted from [CGCNN](https://github.com/txie-93/cgcnn) under its [MIT license](LICENSE_CGCNN).
