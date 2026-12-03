"""Train XceptionTime on temporal sequence windows (ideal on Colab GPU)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.behaviour import (
    FEATURE_SETS,
    XceptionTimeTrainer,
    build_sequence_tensor,
    compute_classification_metrics,
    merge_track_features,
    split_windows_by_group,
)
from src.utils.io import ensure_dir, write_json


def _assign_sequence_labels(
    meta_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    group_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach window labels and split metadata onto sequence meta rows."""
    merged = meta_df.merge(
        group_df[["track_id", "window_start", "window_end", "session_id", "location_id", "actor_id", "label"]],
        on=["track_id", "window_start", "window_end"],
        how="left",
    )
    merged["label"] = merged["label"].fillna("unlabeled")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XceptionTime temporal behaviour classifier")
    parser.add_argument("--tracks", required=True, help="Merged trajectories CSV or directory")
    parser.add_argument("--interactions", default=None)
    parser.add_argument("--pose", default=None)
    parser.add_argument("--windows", required=True, help="Window features.parquet containing labels & group IDs")
    parser.add_argument("--out", default="models/behaviour/xceptiontime")
    parser.add_argument("--feature-set", default="full", choices=list(FEATURE_SETS))
    parser.add_argument("--group-col", default="session_id", choices=["session_id", "location_id", "actor_id"])
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--window-stride", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--positive-label", default="suspicious_associated")
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    traj_df = pd.read_csv(args.tracks)
    inter_df = pd.read_csv(args.interactions) if args.interactions else None
    pose_df = pd.read_csv(args.pose) if args.pose else None
    win_df = pd.read_parquet(args.windows)

    merged = merge_track_features(traj_df, inter_df, pose_df)
    X_seq, meta_df, channels = build_sequence_tensor(
        merged,
        window_size=args.window_size,
        window_stride=args.window_stride,
        feature_set=args.feature_set,
    )
    meta_labeled = _assign_sequence_labels(meta_df, win_df, win_df)
    valid_mask = meta_labeled["label"].astype(str) != "unlabeled"
    X_seq = X_seq[valid_mask.to_numpy()]
    meta_labeled = meta_labeled[valid_mask].reset_index(drop=True)

    tr_df, va_df, te_df = split_windows_by_group(meta_labeled, group_col=args.group_col)
    le = LabelEncoder()
    le.fit(meta_labeled["label"].astype(str))
    class_names = le.classes_.tolist()

    X_tr, y_tr = X_seq[tr_df.index.to_numpy()], le.transform(tr_df["label"].astype(str))
    X_va, y_va = X_seq[va_df.index.to_numpy()], le.transform(va_df["label"].astype(str))
    X_te, y_te = X_seq[te_df.index.to_numpy()], le.transform(te_df["label"].astype(str))

    trainer = XceptionTimeTrainer(
        in_channels=X_seq.shape[1],
        num_classes=len(class_names),
        class_names=class_names,
        channel_names=channels,
        lr=args.lr,
        device=args.device,
    )
    history = trainer.fit(X_tr, y_tr, X_va, y_va, epochs=args.epochs, batch_size=args.batch_size)
    val_metrics = compute_classification_metrics(y_va, trainer.predict_proba(X_va), class_names, args.positive_label)
    test_metrics = compute_classification_metrics(y_te, trainer.predict_proba(X_te), class_names, args.positive_label)

    ckpt_path, _ = trainer.save(
        out_dir / f"xceptiontime_{args.feature_set}.pt",
        extra_metadata={
            "feature_set": args.feature_set,
            "group_col": args.group_col,
            "window_size": args.window_size,
            "epochs": args.epochs,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
    )
    write_json(out_dir / "history.json", {"history": history, "val": val_metrics, "test": test_metrics})
    print(f"Saved XceptionTime checkpoint to {ckpt_path}")
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
