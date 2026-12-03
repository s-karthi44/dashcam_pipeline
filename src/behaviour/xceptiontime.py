"""XceptionTime temporal sequence classifier (PRD Section 15 - Main Temporal Model).

Consumes (N, C, T) multi-channel time-series windows rather than isolated frames.
Designed to run cleanly on both CPU (unit tests) and Colab GPU (main training).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.io import ensure_dir, write_json


class SeparableConv1d(nn.Module):
    """Depthwise separable 1D convolution with symmetric padding."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class XceptionModule1d(nn.Module):
    """Multi-scale separable convolution block (XceptionTime core)."""

    def __init__(self, in_channels: int, nf: int = 32, bottleneck: int = 32) -> None:
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_channels, bottleneck, kernel_size=1, bias=False)
            if in_channels > 1
            else nn.Identity()
        )
        bn_ch = bottleneck if in_channels > 1 else in_channels
        self.conv_s = SeparableConv1d(bn_ch, nf, kernel_size=3)
        self.conv_m = SeparableConv1d(bn_ch, nf, kernel_size=5)
        self.conv_l = SeparableConv1d(bn_ch, nf, kernel_size=9)
        self.maxpool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, nf, kernel_size=1, bias=False),
        )
        self.bn = nn.BatchNorm1d(nf * 4)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        out = torch.cat([self.conv_s(z), self.conv_m(z), self.conv_l(z), self.maxpool(x)], dim=1)
        return self.act(self.bn(out))


class XceptionBlock1d(nn.Module):
    """Pair of XceptionModule1d layers with a residual shortcut."""

    def __init__(self, in_channels: int, nf: int = 32) -> None:
        super().__init__()
        out_ch = nf * 4
        self.m1 = XceptionModule1d(in_channels, nf=nf, bottleneck=max(16, nf))
        self.m2 = XceptionModule1d(out_ch, nf=nf, bottleneck=max(16, nf))
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_channels != out_ch
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.m2(self.m1(x))
        return self.act(y + self.shortcut(x))


class XceptionTimeNet(nn.Module):
    """1D XceptionTime network for temporal window classification."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        nf: int = 32,
        num_blocks: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.nf = int(nf)
        self.num_blocks = int(num_blocks)
        self.dropout_rate = float(dropout)

        blocks: list[nn.Module] = []
        ch = in_channels
        for _ in range(num_blocks):
            blk = XceptionBlock1d(ch, nf=nf)
            blocks.append(blk)
            ch = nf * 4
        self.backbone = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(ch, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        z = self.pool(z)
        return self.head(z)


class XceptionTimeTrainer:
    """Training, inference, and metadata-aware checkpoint wrapper for XceptionTimeNet."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        class_names: list[str] | None = None,
        channel_names: list[str] | None = None,
        nf: int = 32,
        num_blocks: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.channel_names = channel_names or []
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.model = XceptionTimeNet(
            in_channels=in_channels,
            num_classes=num_classes,
            nf=nf,
            num_blocks=num_blocks,
            dropout=dropout,
        ).to(self.device)
        self.lr = float(lr)

    def _fit_norm(self, X: np.ndarray) -> None:
        self.mean = X.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.std = np.maximum(X.std(axis=(0, 2), keepdims=True), 1e-5).astype(np.float32)

    def _apply_norm(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return X.astype(np.float32)
        return ((X - self.mean) / self.std).astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 25,
        batch_size: int = 32,
        seed: int = 42,
    ) -> list[dict[str, float]]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        self._fit_norm(X_train)
        X_tr_n = self._apply_norm(X_train)
        ds = TensorDataset(
            torch.from_numpy(X_tr_n),
            torch.from_numpy(np.asarray(y_train, dtype=np.int64)),
        )
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

        # Class weighting for imbalanced datasets
        counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=self.model.num_classes)
        weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 1.0).astype(np.float32)
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(self.device))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        best_val_loss = float("inf")
        best_state = None
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            tr_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item()) * len(xb)
            tr_loss /= max(1, len(ds))

            row = {"epoch": float(epoch), "train_loss": round(tr_loss, 5)}
            if X_val is not None and y_val is not None and len(X_val) > 0:
                self.model.eval()
                with torch.no_grad():
                    xv = torch.from_numpy(self._apply_norm(X_val)).to(self.device)
                    yv = torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(self.device)
                    v_loss = float(criterion(self.model(xv), yv).item())
                row["val_loss"] = round(v_loss, 5)
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            history.append(row)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_n = self._apply_norm(X)
        with torch.no_grad():
            xt = torch.from_numpy(X_n).to(self.device)
            logits = self.model(xt)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return np.asarray(probs, dtype=np.float32)

    def save(self, out_path: str | Path, extra_metadata: dict[str, Any] | None = None) -> tuple[Path, Path]:
        ckpt_path = Path(out_path)
        ensure_dir(ckpt_path.parent)
        ckpt = {
            "state_dict": self.model.state_dict(),
            "in_channels": self.model.in_channels,
            "num_classes": self.model.num_classes,
            "nf": self.model.nf,
            "num_blocks": self.model.num_blocks,
            "dropout": self.model.dropout_rate,
            "class_names": self.class_names,
            "channel_names": self.channel_names,
            "mean": self.mean,
            "std": self.std,
        }
        torch.save(ckpt, ckpt_path)

        meta_path = ckpt_path.with_suffix(".meta.json")
        meta = {
            "model_name": "xceptiontime",
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "in_channels": self.model.in_channels,
            "num_classes": self.model.num_classes,
            "class_names": self.class_names,
            "channel_names": self.channel_names,
            **(extra_metadata or {}),
        }
        write_json(meta_path, meta)
        return ckpt_path, meta_path

    @classmethod
    def load(cls, ckpt_path: str | Path, device: str | None = None) -> "XceptionTimeTrainer":
        map_loc = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=map_loc, weights_only=False)
        obj = cls(
            in_channels=ckpt["in_channels"],
            num_classes=ckpt["num_classes"],
            class_names=ckpt.get("class_names"),
            channel_names=ckpt.get("channel_names"),
            nf=ckpt.get("nf", 32),
            num_blocks=ckpt.get("num_blocks", 2),
            dropout=ckpt.get("dropout", 0.2),
            device=map_loc,
        )
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.mean = ckpt.get("mean")
        obj.std = ckpt.get("std")
        return obj
