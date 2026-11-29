"""Standalone Animal-ID 5-fold CV for Linear SVM baseline on 60-D features (Table 3; S1)."""

import argparse
import csv
from dataclasses import asdict, dataclass
import glob
import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


LABEL_NAMES: List[str] = [
    "Displacement",
    "Grazing",
    "Ruminating_Chewing",
    "Other",
    "Resting",
]
NUM_CLASSES = len(LABEL_NAMES)
MODEL_LABEL = "Linear SVM"


@dataclass
class MLConfig:
    """Reproducible configuration for Linear SVM 5-fold CV."""

    data_dir: str
    out_dir: str
    no_search: bool = False
    search_iter: int = 12
    inner_cv: int = 3
    n_jobs: int = -1
    seed: int = 42


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str) -> None:
    """Create directory if non-empty and missing."""
    if path:
        os.makedirs(path, exist_ok=True)


def fold_mapping() -> List[Tuple[List[int], int]]:
    """Return outer 5-fold splits matching test folds 4, 3, 2, 1, 0 (S2 Table)."""
    maps = []
    for i in range(5):
        test_fold = (4 - i) % 5
        train_folds = [x for x in range(5) if x != test_fold]
        maps.append((train_folds, test_fold))
    return maps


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


def _skew(x: np.ndarray) -> float:
    x = x.astype(np.float64, copy=False)
    mu, s = x.mean(), x.std()
    if s == 0:
        return 0.0
    return float(np.mean((x - mu) ** 3) / (s ** 3 + 1e-12))


def _kurtosis_excess(x: np.ndarray) -> float:
    x = x.astype(np.float64, copy=False)
    mu, s = x.mean(), x.std()
    if s == 0:
        return 0.0
    return float(np.mean((x - mu) ** 4) / (s ** 4 + 1e-12) - 3.0)


def _zero_cross_rate(x: np.ndarray) -> float:
    s = np.sign(x.astype(np.float64, copy=False))
    return float(np.mean(s[1:] * s[:-1] < 0))


def _spectral_entropy(mag: np.ndarray) -> float:
    p = mag.astype(np.float64, copy=False) ** 2
    total = p.sum()
    if total <= 0:
        return 0.0
    p = np.clip(p / total, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / math.log(len(p)))


def extract_features_one(window_tc: np.ndarray) -> np.ndarray:
    """Extract 60 time- and frequency-domain features across X, Y, Z, and vector magnitude."""
    x, y, z = window_tc[:, 0], window_tc[:, 1], window_tc[:, 2]
    vm = np.sqrt(x * x + y * y + z * z)

    feats = []
    for sig in (x, y, z, vm):
        sig = sig.astype(np.float64, copy=False)
        mean = sig.mean()
        std = sig.std()
        mn, mx = sig.min(), sig.max()
        med = np.median(sig)
        ptp = mx - mn
        rms = math.sqrt(float(np.mean(sig ** 2)))
        energy = float(np.sum(sig ** 2))
        zcr = _zero_cross_rate(sig)
        sk = _skew(sig)
        ku = _kurtosis_excess(sig)

        mag = np.abs(np.fft.rfft(sig))
        spec_energy = float(np.sum(mag ** 2))
        dom_bin = int(np.argmax(mag[1:]) + 1) if len(mag) > 1 else 0
        sent = _spectral_entropy(mag + 1e-12)
        if len(mag) > 5:
            cut = max(2, int(0.2 * len(mag)))
            low_ratio = float(np.sum(mag[1:cut] ** 2)) / float(np.sum(mag[1:] ** 2) + 1e-12)
        else:
            low_ratio = 0.0

        feats.extend([
            mean, std, mn, mx, med, ptp, rms, energy,
            zcr, sk, ku, spec_energy, float(dom_bin), sent, low_ratio,
        ])
    return np.asarray(feats, dtype=np.float32)


def extract_features_batch(x: np.ndarray) -> np.ndarray:
    """Extract 60-dimensional features for a batch of (N, T, 3) windows."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array, got {x.shape}")
    xt = x if x.shape[2] == 3 else np.transpose(x, (0, 2, 1))
    out = np.empty((xt.shape[0], 60), dtype=np.float32)
    for i in range(xt.shape[0]):
        out[i] = extract_features_one(xt[i])
    return out


def load_fold_features(fold_dir: str, batch_size: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Load shards from one fold directory and compute 60-D feature matrix in memory."""
    x_files, y_files = list_shards(fold_dir)
    feats_list, y_list = [], []
    for xf, yf in zip(x_files, y_files):
        x_mm = np.load(xf, mmap_mode="r")
        y_arr = np.load(yf).astype(np.int64)
        n = x_mm.shape[0]
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            feats_list.append(extract_features_batch(np.asarray(x_mm[s:e])))
        y_list.append(y_arr)
    return np.concatenate(feats_list, axis=0), np.concatenate(y_list, axis=0)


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
            "row_type", "cv_iteration", "test_fold", "train_folds", "accuracy", "macro_f1", "weighted_f1",
        ])
        for r in ordered:
            train_str = ",".join(str(x) for x in r["train_folds"])
            writer.writerow([
                "fold", r["cv_idx"], r["test_fold"], train_str,
                f"{r['test_accuracy']:.6f}", f"{r['test_macro_f1']:.6f}", f"{r['test_weighted_f1']:.6f}",
            ])
        writer.writerow(["mean", "", "", "", f"{acc.mean():.6f}", f"{mf1.mean():.6f}", f"{wf1.mean():.6f}"])
        writer.writerow(["std", "", "", "", f"{acc_std:.6f}", f"{mf1_std:.6f}", f"{wf1_std:.6f}"])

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


def summarize_and_save(results: List[Dict], cfg: MLConfig) -> Dict:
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
        "fold_results": [
            {
                "cv_iteration": r["cv_idx"],
                "test_fold": r["test_fold"],
                "train_folds": r["train_folds"],
                "best_params": r["best_params"],
                "best_inner_cv_macro_f1": r["best_inner_cv_macro_f1"],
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


def run_svm_fold(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, cfg: MLConfig
) -> Tuple[np.ndarray, Dict, Optional[float]]:
    """Fit StandardScaler + LinearSVC with optional randomized inner-CV search for C."""
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        (
            "clf",
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=100000,
                tol=1e-3,
                dual=False,
                random_state=cfg.seed,
            ),
        ),
    ])
    if cfg.no_search:
        pipe.fit(x_tr, y_tr)
        return pipe.predict(x_te), {"clf__C": 1.0}, None

    cv = StratifiedKFold(n_splits=cfg.inner_cv, shuffle=True, random_state=cfg.seed)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions={"clf__C": np.logspace(-3, 3, 50)},
        n_iter=cfg.search_iter,
        scoring="f1_macro",
        cv=cv,
        n_jobs=cfg.n_jobs,
        random_state=cfg.seed,
    )
    search.fit(x_tr, y_tr)
    best_params = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in search.best_params_.items()}
    return search.best_estimator_.predict(x_te), best_params, float(search.best_score_)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Animal-ID 5-fold CV: Linear SVM on 60-D features.")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing fold0..fold4.")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save outputs.")
    parser.add_argument("--no_search", action="store_true", help="Disable inner-CV hyperparameter search.")
    parser.add_argument("--search_iter", type=int, default=12, help="RandomizedSearchCV iterations.")
    parser.add_argument("--inner_cv", type=int, default=3, help="Inner CV folds for hyperparameter tuning.")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MLConfig(**vars(args))
    set_seed(cfg.seed)
    ensure_dir(cfg.out_dir)

    print("==================== ML EXPERIMENT CONFIGURATION ====================")
    print(f"Model      : {MODEL_LABEL}")
    print(json.dumps(asdict(cfg), ensure_ascii=False, indent=2))

    fold_feats, fold_labels = {}, {}
    for k in range(5):
        fold_dir = os.path.join(cfg.data_dir, f"fold{k}")
        if not os.path.isdir(fold_dir):
            raise FileNotFoundError(f"Missing fold directory: {fold_dir}")
        fold_feats[k], fold_labels[k] = load_fold_features(fold_dir)

    results = []
    for cv_idx, (train_folds, test_fold) in enumerate(fold_mapping()):
        x_tr = np.concatenate([fold_feats[k] for k in train_folds], axis=0)
        y_tr = np.concatenate([fold_labels[k] for k in train_folds], axis=0)
        x_te = fold_feats[test_fold]
        y_te = fold_labels[test_fold]

        tr_cnt = np.bincount(y_tr, minlength=NUM_CLASSES)
        te_cnt = np.bincount(y_te, minlength=NUM_CLASSES)
        print(
            f"\n==================== [{MODEL_LABEL} | CV {cv_idx}] "
            f"train={train_folds} | test={test_fold} ===================="
        )
        print("Train class dist: " + ", ".join(f"{LABEL_NAMES[i]}={int(tr_cnt[i])}" for i in range(NUM_CLASSES)))
        print("Test  class dist: " + ", ".join(f"{LABEL_NAMES[i]}={int(te_cnt[i])}" for i in range(NUM_CLASSES)))

        y_pred, best_params, best_inner_score = run_svm_fold(x_tr, y_tr, x_te, cfg)
        if best_inner_score is not None:
            print(f"Inner-CV best Macro-F1={best_inner_score:.4f} | params={best_params}")
        else:
            print(f"Fixed hyperparameters={best_params}")

        rep = compute_metrics(y_te, y_pred)
        print_fold_report(rep, title=f"{MODEL_LABEL} | CV {cv_idx} (test=fold{test_fold})")

        results.append({
            "cv_idx": cv_idx,
            "test_fold": test_fold,
            "train_folds": train_folds,
            "best_params": best_params,
            "best_inner_cv_macro_f1": best_inner_score,
            "test_accuracy": rep["accuracy"],
            "test_macro_f1": rep["macro_f1"],
            "test_weighted_f1": rep["weighted_f1"],
            "per_class": rep["per_class"],
            "test_cm": np.array(rep["confusion_matrix"], dtype=np.int64),
        })

    summarize_and_save(results, cfg)


if __name__ == "__main__":
    main()
