"""Evaluate saved behaviour models and inter-annotator Cohen's kappa (PRD Section 13 & 29)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.behaviour import TabularBehaviourModel, compute_inter_annotator_kappa
from src.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate behaviour model or annotator kappa")
    parser.add_argument("--model", default=None, help="Path to saved .joblib baseline model")
    parser.add_argument("--features", default=None, help="Path to test features.parquet")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--positive-label", default="suspicious_associated")
    parser.add_argument("--ann-a", default=None, help="Annotator A CSV (with label column)")
    parser.add_argument("--ann-b", default=None, help="Annotator B CSV (with label column)")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = {}
    if args.model and args.features:
        model = TabularBehaviourModel.load(args.model)
        df = pd.read_parquet(args.features)
        df = df[df[args.label_col].astype(str) != "unlabeled"].copy()
        report["model_eval"] = model.evaluate(
            df,
            label_col=args.label_col,
            positive_label=args.positive_label,
        )

    if args.ann_a and args.ann_b:
        df_a = pd.read_csv(args.ann_a)
        df_b = pd.read_csv(args.ann_b)
        kappa = compute_inter_annotator_kappa(
            df_a[args.label_col].astype(str).tolist(),
            df_b[args.label_col].astype(str).tolist(),
        )
        report["cohens_kappa"] = round(kappa, 4)

    if args.out:
        write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
