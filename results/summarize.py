"""Recompute five-seed metrics from the archived predictions, without training."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = (6, 42, 107, 301, 1006)
ANGLES = ("no_angle", "scalar", "fourier_1", "fourier_3", "fourier_5")
SPLITS = {"validation": "val_SSE.csv", "test": "test_B.csv"}
KEYS = [
    "experiment",
    "split",
    "model",
    "property",
    "seed",
    "encoding",
    "training",
    "n_li",
]
METRICS = ["r2_log10", "mae_log10", "mae_GPa"]


def expected_runs():
    for prop, seed in product(("K", "G"), SEEDS):
        angle = "scalar" if prop == "K" else "fourier_5"
        for model in ("AGE-Net", "CGCNN", "ALIGNN"):
            setting = (model, prop, seed, angle if model == "AGE-Net" else "default")
            for split in SPLITS:
                yield ("main", split, *setting, "joint", 536)
            if model != "ALIGNN":
                yield ("li_only", "validation", *setting, "li_only", 536)
        for encoding in ANGLES:
            if encoding != angle:
                yield (
                    "angle",
                    "validation",
                    "AGE-Net",
                    prop,
                    seed,
                    encoding,
                    "joint",
                    536,
                )
        for size, training in product((107, 214, 321, 428, 536), ("joint", "li_only")):
            yield (
                "learning_curve",
                "test",
                "AGE-Net",
                prop,
                seed,
                angle,
                training,
                size,
            )


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def by_id(path):
    return read_csv(path).set_index("material_id", verify_integrity=True).sort_index()


def recompute():
    labels = {s: by_id(HERE.parent / "data/splits" / f) for s, f in SPLITS.items()}
    reference = by_id(HERE.parent / "outputs/test_B_predictions.csv")
    if not reference.index.equals(labels["test"].index):
        raise ValueError("Seed 42 reference IDs differ from the test split.")
    rows = read_csv(HERE / "predictions.csv")
    if (
        rows.isna().any().any()
        or not np.isfinite(rows[["target_log10", "pred_log10"]]).all().all()
    ):
        raise ValueError("Missing or non-finite prediction data.")
    groups = rows.groupby(KEYS, sort=False)
    if set(groups.groups) != set(expected_runs()):
        raise ValueError("Missing or unexpected combinations of runs and splits.")

    records = []
    for key, group in groups:
        experiment, split, model, prop, seed, *_ = key
        group = group.set_index("material_id", verify_integrity=True).sort_index()
        if len(group) != 115 or not group.index.equals(labels[split].index):
            raise ValueError(f"Expected the 115 {split} IDs for {key}.")
        y = group["target_log10"].to_numpy()
        pred = group["pred_log10"].to_numpy()
        expected = np.log10(labels[split][f"{prop}_VRH"].to_numpy())
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-6, err_msg=str(key))
        if (experiment, split, model, seed) == ("main", "test", "AGE-Net", 42):
            log_ref = reference[f"pred_log10_{prop}"]
            np.testing.assert_allclose(pred, log_ref, rtol=0, atol=3e-7)
            np.testing.assert_allclose(
                10**log_ref, reference[f"pred_{prop}_GPa"], rtol=1e-8
            )
        residual = pred - y
        r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2)
        mae_gpa = np.mean(np.abs(10**pred - 10**y))
        records.append((*key, len(y), r2, np.mean(np.abs(residual)), mae_gpa))
    return pd.DataFrame(records, columns=[*KEYS, "n", *METRICS])


def check_table(name, computed):
    archived = read_csv(HERE / name).set_index(
        computed.index.names, verify_integrity=True
    )
    computed = computed.sort_index()
    archived = archived.sort_index()
    if not computed.index.equals(archived.index) or not computed.columns.equals(
        archived.columns
    ):
        raise ValueError(f"Inconsistent runs or columns in {name}.")
    if name == "performance.csv":
        # ALIGNN exported six-decimal predictions and separately rounded metrics.
        alignn = archived.index.get_level_values("model") == "ALIGNN"
        for mask, tol in [
            (alignn, [0, 1e-5, 1e-5, 1e-3]),
            (~alignn, [0, 1e-7, 1e-7, 1e-5]),
        ]:
            if not (np.abs(computed[mask] - archived[mask]).to_numpy() <= tol).all():
                raise ValueError(f"Predictions disagree with {name}.")
    else:
        np.testing.assert_allclose(computed, archived, rtol=0, atol=1e-10, err_msg=name)


def show(title, frame, levels):
    print(f"\n{title} (mean and sample SD across five seeds)")
    stats = frame.groupby(level=levels).agg(["mean", "std"])
    print(stats.to_string(float_format="{:.6f}".format))


def main():
    runs = recompute()
    keys = ["model", "property", "seed"]
    main_runs = runs[runs.experiment == "main"].set_index(["split", *keys])
    check_table("performance.csv", main_runs[["n", *METRICS]])
    val = runs[runs.split == "validation"]
    # The selected encoding and joint-training runs are already in the main panel.
    angles = val[(val.model == "AGE-Net") & (val.training == "joint")].pivot(
        index=["property", "seed"], columns="encoding", values="r2_log10"
    )[list(ANGLES)]
    check_table("angle_validation_r2.csv", angles)
    training = val[(val.experiment != "angle") & (val.model != "ALIGNN")].pivot(
        index=keys, columns="training", values="r2_log10"
    )[["li_only", "joint"]]
    check_table("joint_validation_r2.csv", training)
    curves = runs[runs.experiment == "learning_curve"].set_index(
        ["property", "training", "n_li", "seed"]
    )
    print(f"Verified {len(runs)} prediction groups of 115 structures each.")
    show("Main comparisons", main_runs[METRICS], ["split", "property", "model"])
    show("Validation R2 by angle encoding", angles, "property")
    gains = angles[list(ANGLES[2:])].sub(angles["scalar"], axis=0)
    show("Paired validation R2 gain over scalar angles", gains, "property")
    print("\nSeeds with higher validation R2 than scalar angles (out of five)")
    print(gains.gt(0).groupby(level="property").sum().to_string())
    training["gain"] = training.joint - training.li_only
    show("Validation R2 by training set", training, ["property", "model"])
    show(
        "Learning curves, test R2",
        curves[["r2_log10"]],
        ["property", "training", "n_li"],
    )


if __name__ == "__main__":
    main()
