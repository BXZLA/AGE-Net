# AGE-Net

AGE-Net predicts the Voigt–Reuss–Hill bulk modulus (K) and shear modulus (G) of crystals from CIF files.

## Repository structure

- [agenet/](agenet/) — model, training and prediction code
- [data/](data/) — crystal structures, fixed data splits and the split script
- [checkpoints/](checkpoints/) — trained K and G models for seed 42
- [outputs/](outputs/) — test predictions for seed 42
- [results/](results/) — five-seed predictions, model comparisons and ablation studies

## Installation

```sh
conda env create -f environment.yml
conda activate agenet-paper
python -m agenet.check
```

## Prediction

Use the supplied test set for a first prediction on CPU.

```sh
python -m agenet.predict --device cpu
```

For new structures, list the IDs in the `material_id` column of `materials.csv` and place the corresponding `<material_id>.cif` files in `cifs/`.

```sh
python -m agenet.predict --input-csv materials.csv --cif-dir cifs
```

Predictions in GPa are saved to `outputs/predictions.csv`.

## Training

```sh
python -m agenet.train --property K
python -m agenet.train --property G
```

See [Results](results/README.md) to reproduce the data split and compute the reported metrics.

## Acknowledgement

The crystal-graph convolution and data loading code are adapted from [CGCNN](https://github.com/txie-93/cgcnn) under the [MIT license](LICENSE_CGCNN).
