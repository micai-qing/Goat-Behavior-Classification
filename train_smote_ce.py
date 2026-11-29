"""Standalone Animal-ID 5-fold CV for CNN-BiLSTM-Attention + SMOTE + Cross-Entropy (Table 3; Fig 6A; S1)."""

import argparse
import bisect
import csv
from dataclasses import asdict, dataclass
import glob
import json
import os
import random
from typing import Dict, List, Optional, Tuple

from imblearn.over_sampling import SMOTE
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


LABEL_NAMES: List[str] = [
    "Displacement",
    "Grazing",
    "Ruminating_Chewing",
    "Other",
    "Resting",
]
NUM_CLASSES = len(LABEL_NAMES)
MODEL_LABEL = "CNN-BiLSTM-Attention + SMOTE + CE"


@dataclass
class ExperimentConfig:
    """Reproducible configuration for CNN-BiLSTM-Attention + SMOTE + CE 5-fold CV."""

    data_dir: str
    out_dir: str
    smote_k_neighbors: int = 5
    batch_size: int = 128
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5
    filters: int = 128
    kernel_size: int = 6
    lstm_hidden: int = 64
    attn_dim: int = 64
    grad_clip: float = 1.0
    patience: int = 10
    num_workers: int = 4
    seed: int = 42
    device: str = "cuda"
    save_ckpt: bool = False


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    """Create directory if non-empty and missing."""
    if path:
        os.makedirs(path, exist_ok=True)


def resolve_device(requested: str) -> str:
    """Select CUDA device if requested and available, otherwise CPU."""
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    return "cpu"


def fold_mapping() -> List[Tuple[List[int], int]]:
    """Return outer 5-fold splits matching test folds 4, 3, 2, 1, 0 (S2 Table)."""
    maps = []
    for i in range(5):
        test_fold = (4 - i) % 5
        train_folds = [x for x in range(5) if x != test_fold]
        maps.append((train_folds, test_fold))
    return maps


def pick_val_fold(train_folds: List[int]) -> int:
    """Select the fixed validation fold from non-test folds (fold 3 when test=4, else fold 4)."""
    return train_folds[-1]


def list_shards(folder: str) -> Tuple[List[str], List[str]]:
    """List sorted X_*.npy and corresponding y_*.npy files in a fold directory."""
    x_files = sorted(glob.glob(os.path.join(folder, "X_*.npy")))
    if not x_files:
        raise FileNotFoundError(f"No X_*.npy in {folder}")
    y_files = [os.path.join(os.path.dirname(xf), os.path.basename(xf).replace("X_", "y_", 1)) for xf in x_files]
    for yf in y_files:
        if not os.path.exists(yf):
            raise FileNotFoundError(f"Missing {yf}")
    return x_files, y_files


def count_folder_labels(folders: List[str]) -> Tuple[int, np.ndarray]:
    """Count total windows and per-class distribution across fold shard directories."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for folder in folders:
        _, y_files = list_shards(folder)
        for yf in y_files:
            y = np.load(yf, mmap_mode="r")
            counts += np.bincount(y.astype(np.int64), minlength=NUM_CLASSES)
    return int(counts.sum()), counts


def format_class_counts(counts: np.ndarray) -> str:
    """Format class distribution counts cleanly for console logs."""
    return ", ".join(f"{LABEL_NAMES[i]}={int(counts[i])}" for i in range(NUM_CLASSES))


def compute_mean_std_from_folders(folders: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise Z-score mean and std from training folds only using parallel Welford."""
    count = 0
    mean = np.zeros(3, dtype=np.float64)
    m2 = np.zeros(3, dtype=np.float64)

    for folder in folders:
        x_files, _ = list_shards(folder)
        for xf in x_files:
            x_mm = np.load(xf, mmap_mode="r")
            n = x_mm.shape[0]
            for i in range(0, n, 4096):
                blk = np.asarray(x_mm[i : i + 4096], dtype=np.float64).reshape(-1, 3)
                m = blk.shape[0]
                if m == 0:
                    continue
                mean_b = blk.mean(axis=0)
                m2_b = np.sum((blk - mean_b) ** 2, axis=0)
                if count == 0:
                    mean, m2, count = mean_b, m2_b, m
                else:
                    new_count = count + m
                    delta = mean_b - mean
                    mean = mean + delta * (m / new_count)
                    m2 = m2 + m2_b + (delta ** 2) * (count * m / new_count)
                    count = new_count

    var = m2 / max(1, count - 1)
    std = np.sqrt(var + 1e-12)
    return mean.astype(np.float32), std.astype(np.float32)


class ZScoreNormalizer:
    """Channel-wise Z-score normalizer."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, eps: float = 1e-6):
        self.mean = mean.reshape(1, 3).astype(np.float32)
        self.std = std.reshape(1, 3).astype(np.float32)
        self.eps = eps

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + self.eps)


class MultiFolderNPYDataset(Dataset):
    """Memory-mapped dataset across one or more fold shard directories."""

    def __init__(self, folders: List[str], normalizer: Optional[ZScoreNormalizer] = None):
        self.normalizer = normalizer
        self.x_arrays = []
        self.y_arrays = []
        self.cum = [0]

        total = 0
        for folder in folders:
            x_files, y_files = list_shards(folder)
            for xf, yf in zip(x_files, y_files):
                x_arr = np.load(xf, mmap_mode="r")
                y_arr = np.load(yf, mmap_mode="r")
                if x_arr.shape[0] != y_arr.shape[0]:
                    raise ValueError(f"Shard length mismatch: {xf} vs {yf}")
                self.x_arrays.append(x_arr)
                self.y_arrays.append(y_arr)
                total += int(y_arr.shape[0])
                self.cum.append(total)

    def __len__(self) -> int:
        return self.cum[-1]

    def __getitem__(self, idx: int):
        shard = bisect.bisect_right(self.cum, idx) - 1
        off = idx - self.cum[shard]
        x = np.array(self.x_arrays[shard][off], dtype=np.float32)
        y = int(self.y_arrays[shard][off])
        if self.normalizer is not None:
            x = self.normalizer(x)
        return torch.from_numpy(x).transpose(0, 1), torch.tensor(y, dtype=torch.long)


class InMemoryDataset(Dataset):
    """In-memory window dataset for SMOTE-resampled training windows."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]).transpose(0, 1), torch.tensor(int(self.y[idx]), dtype=torch.long)


def load_all_windows(folders: List[str], normalizer: Optional[ZScoreNormalizer] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load and optionally normalize all windows from fold directories."""
    all_x, all_y = [], []
    for folder in folders:
        x_files, y_files = list_shards(folder)
        for xf, yf in zip(x_files, y_files):
            all_x.append(np.load(xf).astype(np.float32))
            all_y.append(np.load(yf))
    x = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)
    if normalizer is not None:
        x = normalizer(x)
    return x, y


def apply_smote(x: np.ndarray, y: np.ndarray, k_neighbors: int = 5, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE oversampling strictly on normalized training windows."""
    n, t, c = x.shape
    smote = SMOTE(sampling_strategy="auto", k_neighbors=k_neighbors, random_state=seed)
    x_res, y_res = smote.fit_resample(x.reshape(n, t * c), y)
    return x_res.reshape(-1, t, c).astype(np.float32), y_res.astype(np.int64)


class Conv1dSame(nn.Module):
    """1D convolution with asymmetric same padding for even/odd kernel sizes."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, bias: bool = True):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = (self.k - 1) // 2
        right = (self.k - 1) - left
        return self.conv(F.pad(x, (left, right)))


class TemporalAttention(nn.Module):
    """MLP-scored temporal attention pooling over BiLSTM hidden states."""

    def __init__(self, feat_dim: int, attn_dim: int = 64):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(feat_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )

    def forward(self, h: torch.Tensor):
        scores = self.scorer(h).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        ctx = torch.sum(h * weights.unsqueeze(-1), dim=1)
        return ctx, weights


class CNNBackbone(nn.Module):
    """Two-layer 1D CNN front end."""

    def __init__(self, filters: int = 128, kernel_size: int = 6, dropout: float = 0.5):
        super().__init__()
        self.conv1 = Conv1dSame(3, filters, kernel_size, bias=True)
        self.bn1 = nn.BatchNorm1d(filters)
        self.conv2 = Conv1dSame(filters, filters, kernel_size, bias=True)
        self.bn2 = nn.BatchNorm1d(filters)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=dropout)
        self.pool = nn.MaxPool1d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.drop(x)
        return self.pool(x)


class CNNBiLSTMAttention(nn.Module):
    """CNN-BiLSTM with MLP-scored temporal attention pooling."""

    def __init__(
        self,
        num_classes: int = 5,
        filters: int = 128,
        kernel_size: int = 6,
        dropout: float = 0.5,
        lstm_hidden: int = 64,
        attn_dim: int = 64,
    ):
        super().__init__()
        self.cnn = CNNBackbone(filters=filters, kernel_size=kernel_size, dropout=dropout)
        self.bilstm = nn.LSTM(filters, lstm_hidden, num_layers=1, bidirectional=True, batch_first=True)
        self.attn = TemporalAttention(2 * lstm_hidden, attn_dim)
        self.fc = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, x: torch.Tensor):
        x = self.cnn(x).transpose(1, 2)
        h, _ = self.bilstm(x)
        ctx, attn_w = self.attn(h)
        return self.fc(ctx), attn_w


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params) for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute overall and per-class classification metrics and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    sup_sum = sup.sum()
    weighted_f1 = float(np.sum(f1 * sup) / max(1, sup_sum))
    macro_f1 = float(np.mean(f1))

    return {
        "accuracy": float(acc),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": [
            {
                "name": LABEL_NAMES[i],
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in range(NUM_CLASSES)
        ],
        "confusion_matrix": cm.tolist(),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epoch: int,
    grad_clip: float = 1.0,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss, n = 0.0, 0
    for x, y in tqdm(loader, desc=f"Train ep{epoch:03d}", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n += bs
    return total_loss / max(1, n)


@torch.no_grad()
def eval_window_level(model: nn.Module, loader: DataLoader, device: str, desc: str) -> Dict:
    """Evaluate a PyTorch model on a DataLoader."""
    model.eval()
    y_true_all, y_pred_all = [], []
    for x, y in tqdm(loader, desc=desc, leave=False):
        logits, _ = model(x.to(device))
        y_true_all.append(y.numpy())
        y_pred_all.append(torch.argmax(logits, dim=1).cpu().numpy())
    return compute_metrics(np.concatenate(y_true_all), np.concatenate(y_pred_all))


def print_cm(cm: np.ndarray, labels: List[str], title: str, normalize: bool = False) -> None:
    """Print an aligned labeled confusion matrix table to stdout."""
    print(f"\n[{title}]")
    width = max(len(lbl) for lbl in labels) + 2
    col_w = max(10, min(width, 19))
    header = " " * width + "".join(f"{lbl[:col_w - 1]:>{col_w}s}" for lbl in labels)
    print(header)
    for i, lbl in enumerate(labels):
        if normalize:
            cells = "".join(f"{cm[i, j] * 100:>{col_w - 1}.1f}%" for j in range(len(labels)))
        else:
            cells = "".join(f"{int(cm[i, j]):>{col_w}d}" for j in range(len(labels)))
        print(f"{lbl:<{width}s}{cells}")


def print_fold_report(rep: Dict, title: str) -> None:
    """Print overall metrics, per-class P/R/F1/Support, and count confusion matrix for one fold."""
    print(f"\n-------------------- {title} --------------------")
    print(
        f"Accuracy={rep['accuracy']:.4f} ({rep['accuracy'] * 100:.2f}%) | "
        f"Macro-F1={rep['macro_f1']:.4f} ({rep['macro_f1'] * 100:.2f}%) | "
        f"Weighted-F1={rep['weighted_f1']:.4f} ({rep['weighted_f1'] * 100:.2f}%)"
    )
    print(f"{'Class':<20s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>10s}")
    for pc in rep["per_class"]:
        print(
            f"{pc['name']:<20s} "
            f"{pc['precision']:>10.4f} "
            f"{pc['recall']:>10.4f} "
            f"{pc['f1']:>10.4f} "
            f"{pc['support']:>10d}"
        )
    cm = np.asarray(rep["confusion_matrix"], dtype=np.int64)
    print_cm(cm, LABEL_NAMES, f"{title} - Confusion Matrix (Counts)", normalize=False)


def row_normalize_cm(cm: np.ndarray) -> np.ndarray:
    """Row-normalize a confusion matrix to proportions summing to 1 per true class."""
    cm = cm.astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return cm / row_sum


def plot_confusion_matrix(cm_norm: np.ndarray, save_path: str, dpi: int = 300) -> None:
    """Plot clean row-normalized percentage confusion matrix matching manuscript style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(os.path.dirname(save_path))
    ann = cm_norm * 100.0

    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
    }):
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=10)

        ax.set_xlabel("Predicted label", fontsize=12)
        ax.set_ylabel("True label", fontsize=12)
        ax.set_xticks(np.arange(NUM_CLASSES))
        ax.set_yticks(np.arange(NUM_CLASSES))
        ax.set_xticklabels(LABEL_NAMES, rotation=45, ha="right", fontsize=10)
        ax.set_yticklabels(LABEL_NAMES, fontsize=10)
        ax.grid(False)

        thresh = (cm_norm.max() + cm_norm.min()) / 2.0
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                val = cm_norm[i, j]
                ax.text(
                    j,
                    i,
                    f"{ann[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if val > thresh else "black",
                )

        fig.tight_layout()
        fig.savefig(save_path, dpi=dpi)
        plt.close(fig)


def save_csv_tables(
    out_dir: str,
    ordered: List[Dict],
    per_class_summary: List[Dict],
    acc: np.ndarray,
    mf1: np.ndarray,
    wf1: np.ndarray,
) -> None:
    """Write paper-ready fold summary and class-wise CSV tables."""
    acc_std = float(acc.std(ddof=1)) if len(acc) > 1 else 0.0
    mf1_std = float(mf1.std(ddof=1)) if len(mf1) > 1 else 0.0
    wf1_std = float(wf1.std(ddof=1)) if len(wf1) > 1 else 0.0

    with open(os.path.join(out_dir, "cv_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "row_type", "cv_iteration", "test_fold", "val_fold", "train_folds",
            "best_epoch", "best_val_macro_f1", "accuracy", "macro_f1", "weighted_f1",
        ])
        for r in ordered:
            train_str = ",".join(str(x) for x in r["train_folds"])
            writer.writerow([
                "fold", r["cv_idx"], r["test_fold"], r["val_fold"], train_str,
                r["best_epoch"], f"{r['best_val_macro_f1']:.6f}",
                f"{r['test_accuracy']:.6f}", f"{r['test_macro_f1']:.6f}", f"{r['test_weighted_f1']:.6f}",
            ])
        writer.writerow(["mean", "", "", "", "", "", "", f"{acc.mean():.6f}", f"{mf1.mean():.6f}", f"{wf1.mean():.6f}"])
        writer.writerow(["std", "", "", "", "", "", "", f"{acc_std:.6f}", f"{mf1_std:.6f}", f"{wf1_std:.6f}"])

    with open(os.path.join(out_dir, "cv_per_class_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "class_name", "total_support",
            "precision_mean", "precision_std", "recall_mean", "recall_std", "f1_mean", "f1_std",
        ])
        for pc in per_class_summary:
            writer.writerow([
                pc["name"], pc["total_support"],
                f"{pc['precision_mean']:.6f}", f"{pc['precision_std']:.6f}",
                f"{pc['recall_mean']:.6f}", f"{pc['recall_std']:.6f}",
                f"{pc['f1_mean']:.6f}", f"{pc['f1_std']:.6f}",
            ])

    with open(os.path.join(out_dir, "cv_fold_per_class.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test_fold", "cv_iteration", "class_name", "precision", "recall", "f1", "support"])
        for r in ordered:
            for pc in r["per_class"]:
                writer.writerow([
                    r["test_fold"], r["cv_idx"], pc["name"],
                    f"{pc['precision']:.6f}", f"{pc['recall']:.6f}", f"{pc['f1']:.6f}", pc["support"],
                ])


def summarize_and_save(
    results: List[Dict],
    cfg: ExperimentConfig,
    model_params: Dict[str, int],
) -> Dict:
    """Aggregate 5-fold metrics, export JSON/CSV tables, and plot average normalized confusion matrix."""
    ensure_dir(cfg.out_dir)
    ordered = sorted(results, key=lambda r: r["test_fold"])

    acc = np.array([r["test_accuracy"] for r in ordered], dtype=np.float64)
    mf1 = np.array([r["test_macro_f1"] for r in ordered], dtype=np.float64)
    wf1 = np.array([r["test_weighted_f1"] for r in ordered], dtype=np.float64)

    per_class_summary = []
    for c_idx, cname in enumerate(LABEL_NAMES):
        p_arr = np.array([r["per_class"][c_idx]["precision"] for r in ordered], dtype=np.float64)
        r_arr = np.array([r["per_class"][c_idx]["recall"] for r in ordered], dtype=np.float64)
        f_arr = np.array([r["per_class"][c_idx]["f1"] for r in ordered], dtype=np.float64)
        s_total = int(sum(r["per_class"][c_idx]["support"] for r in ordered))
        per_class_summary.append({
            "name": cname,
            "total_support": s_total,
            "precision_mean": float(p_arr.mean()),
            "precision_std": float(p_arr.std(ddof=1)) if len(p_arr) > 1 else 0.0,
            "recall_mean": float(r_arr.mean()),
            "recall_std": float(r_arr.std(ddof=1)) if len(r_arr) > 1 else 0.0,
            "f1_mean": float(f_arr.mean()),
            "f1_std": float(f_arr.std(ddof=1)) if len(f_arr) > 1 else 0.0,
        })

    cm_sum = np.sum([r["test_cm"] for r in ordered], axis=0)
    cm_avg_norm = np.mean([row_normalize_cm(r["test_cm"]) for r in ordered], axis=0)

    summary = {
        "model": MODEL_LABEL,
        "config": asdict(cfg),
        "model_params": model_params,
        "fold_results": [
            {
                "cv_iteration": r["cv_idx"],
                "test_fold": r["test_fold"],
                "val_fold": r["val_fold"],
                "train_folds": r["train_folds"],
                "best_epoch": r["best_epoch"],
                "best_val_macro_f1": r["best_val_macro_f1"],
                "accuracy": r["test_accuracy"],
                "macro_f1": r["test_macro_f1"],
                "weighted_f1": r["test_weighted_f1"],
                "per_class": r["per_class"],
                "confusion_matrix": r["test_cm"].tolist(),
            }
            for r in ordered
        ],
        "mean": {"accuracy": float(acc.mean()), "macro_f1": float(mf1.mean()), "weighted_f1": float(wf1.mean())},
        "std": {
            "accuracy": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "macro_f1": float(mf1.std(ddof=1)) if len(mf1) > 1 else 0.0,
            "weighted_f1": float(wf1.std(ddof=1)) if len(wf1) > 1 else 0.0,
        },
        "per_class_mean_std": per_class_summary,
        "confusion_matrix_sum": cm_sum.tolist(),
        "confusion_matrix_avg_row_norm": cm_avg_norm.tolist(),
    }

    summary_json_path = os.path.join(cfg.out_dir, "summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    save_csv_tables(cfg.out_dir, ordered, per_class_summary, acc, mf1, wf1)

    cm_fig_path = os.path.join(cfg.out_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm_avg_norm, cm_fig_path)

    print(f"\n==================== {MODEL_LABEL} 5-FOLD SUMMARY ====================")
    print(f"Accuracy    : {summary['mean']['accuracy'] * 100:.2f}% ± {summary['std']['accuracy'] * 100:.2f}%")
    print(f"Macro-F1    : {summary['mean']['macro_f1'] * 100:.2f}% ± {summary['std']['macro_f1'] * 100:.2f}%")
    print(f"Weighted-F1 : {summary['mean']['weighted_f1'] * 100:.2f}% ± {summary['std']['weighted_f1'] * 100:.2f}%")
    print("\n[Per-Class 5-Fold Mean ± Std]")
    for pc in per_class_summary:
        print(
            f"  {pc['name']:<20s} (n={pc['total_support']:>7d}) "
            f"P={pc['precision_mean'] * 100:.2f}±{pc['precision_std'] * 100:.2f}%  "
            f"R={pc['recall_mean'] * 100:.2f}±{pc['recall_std'] * 100:.2f}%  "
            f"F1={pc['f1_mean'] * 100:.2f}±{pc['f1_std'] * 100:.2f}%"
        )
    print_cm(cm_sum, LABEL_NAMES, f"{MODEL_LABEL} - Summed 5-Fold Confusion Matrix (Counts)", normalize=False)
    print_cm(cm_avg_norm, LABEL_NAMES, f"{MODEL_LABEL} - Mean Row-Normalized Confusion Matrix (%)", normalize=True)
    print(f"\n[Saved] {summary_json_path}")
    print(f"[Saved] {os.path.join(cfg.out_dir, 'cv_summary.csv')}")
    print(f"[Saved] {os.path.join(cfg.out_dir, 'cv_per_class_summary.csv')}")
    print(f"[Saved] {os.path.join(cfg.out_dir, 'cv_fold_per_class.csv')}")
    print(f"[Saved] {cm_fig_path}")
    return summary


def run_fold(cfg: ExperimentConfig, cv_idx: int, train_folds: List[int], test_fold: int) -> Dict:
    """Train and evaluate one outer cross-validation iteration."""
    device = resolve_device(cfg.device)
    fold_dirs = [os.path.join(cfg.data_dir, f"fold{k}") for k in range(5)]
    for d in fold_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Missing fold directory: {d}")

    val_fold = pick_val_fold(train_folds)
    real_train_folds = [f for f in train_folds if f != val_fold]

    train_dirs = [fold_dirs[k] for k in real_train_folds]
    val_dirs = [fold_dirs[val_fold]]
    test_dirs = [fold_dirs[test_fold]]

    n_tr_raw, tr_counts_raw = count_folder_labels(train_dirs)
    n_val, val_counts = count_folder_labels(val_dirs)
    n_te, te_counts = count_folder_labels(test_dirs)

    print(
        f"\n==================== [CV {cv_idx}] "
        f"train={real_train_folds} | val={val_fold} | test={test_fold} ===================="
    )
    print(f"Windows (Train/Val/Test): {n_tr_raw} / {n_val} / {n_te}")
    print(f"Train class dist (raw)  : {format_class_counts(tr_counts_raw)}")
    print(f"Val   class dist        : {format_class_counts(val_counts)}")
    print(f"Test  class dist        : {format_class_counts(te_counts)}")

    mean, std = compute_mean_std_from_folders(train_dirs)
    normalizer = ZScoreNormalizer(mean, std, eps=1e-6)
    print(f"Z-score (train only)    : mean={np.round(mean, 4).tolist()} | std={np.round(std, 4).tolist()}")

    x_tr, y_tr = load_all_windows(train_dirs, normalizer=normalizer)
    x_tr, y_tr = apply_smote(x_tr, y_tr, k_neighbors=cfg.smote_k_neighbors, seed=cfg.seed)
    smote_counts = np.bincount(y_tr, minlength=NUM_CLASSES)
    print(f"SMOTE resampled train   : total={len(y_tr)} | {format_class_counts(smote_counts)}")

    train_ds = InMemoryDataset(x_tr, y_tr)
    val_ds = MultiFolderNPYDataset(val_dirs, normalizer=normalizer)
    test_ds = MultiFolderNPYDataset(test_dirs, normalizer=normalizer)

    pin = device != "cpu"
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin
    )

    model = CNNBiLSTMAttention(
        num_classes=NUM_CLASSES,
        filters=cfg.filters,
        kernel_size=cfg.kernel_size,
        dropout=cfg.dropout,
        lstm_hidden=cfg.lstm_hidden,
        attn_dim=cfg.attn_dim,
    ).to(device)
    criterion = nn.CrossEntropyLoss(reduction="mean").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_f1 = -1e9
    best_epoch = 0
    best_state = None
    bad = 0

    for ep in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, ep, grad_clip=cfg.grad_clip)
        val_rep = eval_window_level(model, val_loader, device, desc=f"VAL cv{cv_idx} ep{ep:03d}")

        improved = val_rep["macro_f1"] > best_f1 + 1e-6
        if improved:
            best_f1 = val_rep["macro_f1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        tag = " *best" if improved else ""
        print(
            f"[CV {cv_idx} | test={test_fold}] Ep {ep:03d}/{cfg.epochs:03d} | "
            f"loss={tr_loss:.4f} | val_acc={val_rep['accuracy']:.4f} | "
            f"val_macroF1={val_rep['macro_f1']:.4f} | val_wF1={val_rep['weighted_f1']:.4f} | "
            f"bad={bad}/{cfg.patience}{tag}"
        )
        if bad >= cfg.patience:
            print(
                f"[CV {cv_idx} | test={test_fold}] Early stopping triggered at epoch {ep} "
                f"(best_epoch={best_epoch}, best_val_macroF1={best_f1:.4f})"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if cfg.save_ckpt:
            ckpt_path = os.path.join(cfg.out_dir, f"best_cv{cv_idx}_test_fold{test_fold}.pt")
            torch.save(best_state, ckpt_path)
            print(f"[Saved checkpoint] {ckpt_path}")

    test_rep = eval_window_level(model, test_loader, device, desc=f"TEST cv{cv_idx}")
    print_fold_report(test_rep, title=f"{MODEL_LABEL} | CV {cv_idx} (test=fold{test_fold}, best_ep={best_epoch})")

    return {
        "cv_idx": cv_idx,
        "test_fold": test_fold,
        "val_fold": val_fold,
        "train_folds": real_train_folds,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_f1),
        "test_accuracy": test_rep["accuracy"],
        "test_macro_f1": test_rep["macro_f1"],
        "test_weighted_f1": test_rep["weighted_f1"],
        "per_class": test_rep["per_class"],
        "test_cm": np.array(test_rep["confusion_matrix"], dtype=np.int64),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Animal-ID 5-fold CV: CNN-BiLSTM-Attention + SMOTE + CE.")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing fold0..fold4.")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save outputs.")
    parser.add_argument("--smote_k_neighbors", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--filters", type=int, default=128)
    parser.add_argument("--kernel_size", type=int, default=6)
    parser.add_argument("--lstm_hidden", type=int, default=64)
    parser.add_argument("--attn_dim", type=int, default=64)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_ckpt", action="store_true", help="Save best validation checkpoint per fold.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(**vars(args))

    set_seed(cfg.seed)
    ensure_dir(cfg.out_dir)

    device = resolve_device(cfg.device)
    probe = CNNBiLSTMAttention(
        num_classes=NUM_CLASSES,
        filters=cfg.filters,
        kernel_size=cfg.kernel_size,
        dropout=cfg.dropout,
        lstm_hidden=cfg.lstm_hidden,
        attn_dim=cfg.attn_dim,
    )
    total_params, trainable_params = count_parameters(probe)
    del probe

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    print("==================== EXPERIMENT CONFIGURATION ====================")
    print(f"Model      : {MODEL_LABEL}")
    print(f"Device     : {device} ({gpu_name})")
    print(f"Parameters : total={total_params:,} | trainable={trainable_params:,}")
    print(json.dumps(asdict(cfg), ensure_ascii=False, indent=2))

    results = []
    for cv_idx, (train_folds, test_fold) in tqdm(list(enumerate(fold_mapping())), desc=MODEL_LABEL, total=5):
        results.append(run_fold(cfg, cv_idx, train_folds, test_fold))

    summarize_and_save(results, cfg, {"total": total_params, "trainable": trainable_params})


if __name__ == "__main__":
    main()
