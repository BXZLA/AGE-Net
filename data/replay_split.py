"""Reselect the Li split with the original sampling, constraints and score."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent
SPLITS = DATA / "splits"
FILES = ("finetune_train_core.csv", "val_SSE.csv", "test_B.csv")


def crystal_system_label(value) -> str:
    if not isinstance(value, str):
        return "unknown"
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, dict):
            return str(parsed.get("value") or parsed.get("name") or "unknown")
    except Exception:
        pass
    return value


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ratio_GK"] = out["G_VRH"].astype(float) / (out["K_VRH"].astype(float) + 1e-12)
    out["G_ge_27"] = out["G_VRH"].astype(float) >= 27.0
    out["K_ge_150"] = out["K_VRH"].astype(float) >= 150.0
    out["ratio_lt_0.5"] = out["ratio_GK"] < 0.5
    out["ratio_lt_0.6"] = out["ratio_GK"] < 0.6
    out["all_0.5"] = out["G_ge_27"] & out["K_ge_150"] & out["ratio_lt_0.5"]
    out["all_0.6"] = out["G_ge_27"] & out["K_ge_150"] & out["ratio_lt_0.6"]
    out["crystal_label"] = out["crystal_system"].apply(crystal_system_label)
    return out


def label_counts(df: pd.DataFrame) -> Dict[str, int]:
    keys = ["G_ge_27", "K_ge_150", "ratio_lt_0.5", "ratio_lt_0.6", "all_0.5", "all_0.6"]
    return {k: int(df[k].sum()) for k in keys}


def split_score(full: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> float:
    score = 0.0
    parts = [val, test]
    label_weights = {
        "G_ge_27": 2.0,
        "K_ge_150": 4.0,
        "ratio_lt_0.5": 2.0,
        "ratio_lt_0.6": 2.0,
        "all_0.5": 12.0,
        "all_0.6": 12.0,
    }
    for part in parts:
        for col, weight in label_weights.items():
            score += weight * abs(float(full[col].mean()) - float(part[col].mean()))

        for col in [
            "K_VRH",
            "G_VRH",
            "ratio_GK",
            "band_gap",
            "energy_above_hull",
            "nsites",
        ]:
            fq = full[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
            pq = part[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
            scale = max(float(full[col].std()), 1e-8)
            score += float(np.mean(np.abs(fq - pq)) / scale)

        full_crystal = full["crystal_label"].value_counts(normalize=True)
        part_crystal = part["crystal_label"].value_counts(normalize=True)
        for label in set(full_crystal.index) | set(part_crystal.index):
            score += 2.0 * abs(
                float(full_crystal.get(label, 0.0))
                - float(part_crystal.get(label, 0.0))
            )
    return score


def make_split(
    full: pd.DataFrame, args
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    rng = np.random.default_rng(args.seed)
    n = len(full)
    val_n = int(round(n * args.val_frac))
    test_n = int(round(n * args.test_frac))
    all_indices = np.arange(n)
    target_val_05 = max(3, int(round(full["all_0.5"].sum() * val_n / n)))
    target_test_05 = max(3, int(round(full["all_0.5"].sum() * test_n / n)))
    target_val_06 = max(4, int(round(full["all_0.6"].sum() * val_n / n)))
    target_test_06 = max(4, int(round(full["all_0.6"].sum() * test_n / n)))

    best = None
    best_score = float("inf")
    valid = 0
    for draw in range(1, args.n_trials + 1):
        val_idx = rng.choice(all_indices, size=val_n, replace=False)
        rest = np.setdiff1d(all_indices, val_idx, assume_unique=False)
        test_idx = rng.choice(rest, size=test_n, replace=False)
        val = full.iloc[val_idx]
        test = full.iloc[test_idx]
        val_counts = label_counts(val)
        test_counts = label_counts(test)
        if (
            val_counts["all_0.5"] < target_val_05
            or test_counts["all_0.5"] < target_test_05
        ):
            continue
        if (
            val_counts["all_0.6"] < target_val_06
            or test_counts["all_0.6"] < target_test_06
        ):
            continue
        if val["crystal_label"].nunique() < full["crystal_label"].nunique() - 1:
            continue
        if test["crystal_label"].nunique() < full["crystal_label"].nunique() - 1:
            continue
        valid += 1
        score = split_score(full, val, test)
        if score < best_score:
            best_score = score
            best = (val_idx, test_idx)
            best_draw = draw

    if best is None:
        raise SystemExit("No valid split found.")

    print(
        f"{valid} eligible partitions out of {args.n_trials}. Selected draw {best_draw}."
    )
    val_ids = set(full.iloc[best[0]]["material_id"].astype(str))
    test_ids = set(full.iloc[best[1]]["material_id"].astype(str))
    train = full[~full["material_id"].astype(str).isin(val_ids | test_ids)].copy()
    val = full[full["material_id"].astype(str).isin(val_ids)].copy()
    test = full[full["material_id"].astype(str).isin(test_ids)].copy()
    return train, val, test, best_score


def replay():
    pool = pd.read_csv(DATA / "li_pool_order.csv")["material_id"]
    if len(pool) != 766 or pool.nunique() != 766:
        raise ValueError("Expected 766 distinct material IDs in the Li pool.")
    source = pd.read_csv(SPLITS / "non_sse_train.csv")["material_id"]
    if len(source) != 9459 or source.nunique() != 9459 or pool.isin(source).any():
        raise ValueError("Check the non-Li training pool and its overlap with Li IDs.")

    released = [pd.read_csv(SPLITS / name) for name in FILES]
    full = pd.concat(released, ignore_index=True).set_index(
        "material_id", verify_integrity=True
    )
    if set(full.index) != set(pool):
        raise ValueError("The Li pool and the released partitions have different IDs.")
    # Restore the original order before sampling. No split indicators enter scoring.
    full = add_labels(full.loc[pool].reset_index())
    settings = SimpleNamespace(
        seed=20260512, val_frac=0.15, test_frac=0.15, n_trials=50000
    )
    train, val, test, score = make_split(full, settings)
    for name, expected, actual in zip(FILES, released, (train, val, test)):
        ids = actual["material_id"].reset_index(drop=True)
        if not ids.equals(expected["material_id"]):
            raise ValueError(f"Reselected IDs or order differ in {name}.")
        print(f"{name}: {len(actual)} matched IDs in order.")
    print(f"Minimum balance score: {score:.6f}")
    return train, val, test, score


if __name__ == "__main__":
    replay()
