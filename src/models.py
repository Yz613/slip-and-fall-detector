"""Neural and ensemble architectures for temporal pose-guided slip-and-fall detection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class TemporalAttentionPool(nn.Module):
    """Additive attention pooling over temporal hidden states."""

    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, D)
        scores = self.attn(x).squeeze(-1)  # (B, T)
        weights = F.softmax(scores, dim=-1)  # (B, T)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled, weights


class PoseBiGRUAttention(nn.Module):
    """Multi-scale 1D-Conv stem + Bidirectional GRU + Attention/Max/Mean pooling."""

    def __init__(
        self,
        in_dim: int = 103,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        # Multi-scale temporal conv stem (kernels 3 and 5)
        stem_dim = hidden_dim // 2
        self.conv3 = nn.Conv1d(in_dim, stem_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_dim, stem_dim, kernel_size=5, padding=2)
        self.bn_stem = nn.BatchNorm1d(hidden_dim)
        self.stem_drop = nn.Dropout(dropout * 0.7)

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        gru_out_dim = hidden_dim * 2
        self.attn_pool = TemporalAttentionPool(gru_out_dim, hidden=hidden_dim, dropout=dropout)

        # Concatenate attention pool + max pool -> rich global + peak-event representation
        self.head = nn.Sequential(
            nn.LayerNorm(gru_out_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(gru_out_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = self.in_norm(x)
        xt = x.transpose(1, 2)  # (B, D, T)
        h = torch.cat([self.conv3(xt), self.conv5(xt)], dim=1)
        h = F.gelu(self.bn_stem(h))
        h = self.stem_drop(h).transpose(1, 2)  # (B, T, hidden_dim)

        out, _ = self.gru(h)  # (B, T, 2*hidden_dim)
        attn_vec, _ = self.attn_pool(out)
        max_vec = out.max(dim=1).values
        fused = torch.cat([attn_vec, max_vec], dim=-1)
        return self.head(fused).squeeze(-1)


class DilatedResBlock(nn.Module):
    """Residual dilated 1D temporal convolution block with Squeeze-Excitation."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        # Squeeze-and-Excitation
        se_dim = max(channels // 4, 16)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, se_dim),
            nn.GELU(),
            nn.Linear(se_dim, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        scale = self.se(h).unsqueeze(-1)
        return F.gelu(x + h * scale)


class PoseTCNAttention(nn.Module):
    """Dilated Temporal Convolutional Network with SE blocks and Temporal Attention."""

    def __init__(
        self,
        in_dim: int = 103,
        channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            DilatedResBlock(channels, kernel_size=3, dilation=d, dropout=dropout)
            for d in dilations
        ])
        self.attn_pool = TemporalAttentionPool(channels, hidden=channels // 2, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = self.in_norm(x).transpose(1, 2)  # (B, D, T)
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        ht = h.transpose(1, 2)  # (B, T, C)
        attn_vec, _ = self.attn_pool(ht)
        max_vec = ht.max(dim=1).values
        fused = torch.cat([attn_vec, max_vec], dim=-1)
        return self.head(fused).squeeze(-1)


class KinematicEnsembleClassifier:
    """Calibrated tabular ensemble (HGBDT + ExtraTrees + Standardized MLP) on biomechanical kinematics."""

    def __init__(self, seed: int = 42):
        self.hgb = HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=10,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
        self.et = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        self.mlp = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1e-2,
                learning_rate_init=1e-3,
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=seed,
            )),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KinematicEnsembleClassifier":
        self.hgb.fit(X, y)
        self.et.fit(X, y)
        self.mlp.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self.hgb.predict_proba(X)[:, 1]
        p2 = self.et.predict_proba(X)[:, 1]
        p3 = self.mlp.predict_proba(X)[:, 1]
        return 0.45 * p1 + 0.35 * p2 + 0.20 * p3


class StaticFallClassifier:
    """Calibrated ensemble (L2 Logistic Regression + MLP) over DINOv2-small + YOLOv8-Pose features."""

    def __init__(self, seed: int = 42):
        self.lr = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)),
        ])
        self.mlp = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 32),
                alpha=0.1,
                learning_rate_init=1e-3,
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=seed,
            )),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StaticFallClassifier":
        self.lr.fit(X, y)
        self.mlp.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 0.60 * self.lr.predict_proba(X)[:, 1] + 0.40 * self.mlp.predict_proba(X)[:, 1]

