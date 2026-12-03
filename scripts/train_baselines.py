"""Train and compare Random Forest, XGBoost, and LightGBM across PRD feature subsets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.behaviour import (
    FEATURE_SETS,
    LightGBMBehaviourModel,
    RandomForestBehaviourModel,
    XGBoostBehaviourModel,
    get_feature_columns,
    split_windows_by_group,
)
from src.utils.io import ensure_dir, write_json

MODEL_BUILDERS = {
    "random_forest": RandomForestBehaviourModel,
    "xgboost": XGBoostBehaviourModel,
    "lightgbm": LightGBMBehaviourModel,
}


def run_baseline_suite(
    features_df: pd.DataFrame,
    out_dir: str | Path,
    group_col: str = "session_id",
    feature_sets: list[str] | None = None,
    models: list[str] | None = None,
    label_col: str = "label",
    positive_label: str = "suspicious_associated",
) -> pd.DataFrame:
    """Train tabular baselines with leakage-safe group splits and save checkpoints + metrics."""
    out_path = ensure_dir(out_dir)
    train_df, val_df, test_df = split_windows_by_group(features_df, group_col=group_col)

    selected_sets = feature_sets or list(FEATURE_SETS)
    selected_models = models or list(MODEL_BUILDERS)

    rows: list[dict[str, Any]] = []
    for fset in selected_sets:
        cols = get_feature_columns(train_df, feature_set=fset)
        if not cols:
            continue
        for m_name in selected_models:
            model = MODEL_BUILDERS[m_name]()
            model.fit(train_df, cols, label_col=label_col)
            val_m = model.evaluate(val_df, label_col=label_col, positive_label=positive_label)
            test_m = model.evaluate(test_df, label_col=label_col, positive_label=positive_label)

            ckpt_path = out_path / f"{m_name}_{fset}.joblib"
            model.save(
                ckpt_path,
                extra_metadata={
                    "feature_set": fset,
                    "group_col": group_col,
                    "val_metrics": val_m,
                    "test_metrics": test_m,
                },
            )
            rows.append(
                {
                    "model": m_name,
                    "feature_set": fset,
                    "n_features": len(cols),
                    "val_f1": val_m["f1"],
                    "val_pr_auc": val_m["pr_auc"],
                    "test_precision": test_m["precision"],
                    "test_recall": test_m["recall"],
                    "test_f1": test_m["f1"],
                    "test_pr_auc": test_m["pr_auc"],
                    "test_roc_auc": test_m["roc_auc"],
                    "test_fpr": test_m["fpr"],
                    "test_fnr": test_m["fnr"],
                }
            )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_path / "baseline_comparison.csv", index=False)
    write_json(out_path / "baseline_comparison.json", {"results": rows})
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF, XGBoost, and LightGBM behaviour baselines")
    parser.add_argument("--features", required=True, help="Path to features.parquet")
    parser.add_argument("--out", default="models/behaviour/baselines")
    parser.add_argument("--group-col", default="session_id", choices=["session_id", "location_id", "actor_id"])
    parser.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS))
    parser.add_argument("--models", nargs="+", default=list(MODEL_BUILDERS))
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--positive-label", default="suspicious_associated")
    args = parser.parse_args()

    df = pd.read_parquet(args.features)
    df = df[df[args.label_col].astype(str) != "unlabeled"].copy()
    results = run_baseline_suite(
        features_df=df,
        out_dir=args.out,
        group_col=args.group_col,
        feature_sets=args.feature_sets,
        models=args.models,
        label_col=args.label_col,
        positive_label=args.positive_label,
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
