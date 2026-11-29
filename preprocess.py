"""Data preprocessing and Animal-ID-wise five-fold partitioning for CabriTrack."""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm


ORIG_TO_NEW_LABEL: Dict[int, int] = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
LABEL_NAMES: List[str] = [
    "Displacement",
    "Grazing",
    "Ruminating_Chewing",
    "Other",
    "Resting",
]

WINDOW = 250
STRIDE = 250
CHUNK_SIZE = 600_000
MAX_WINDOWS_PER_SHARD = 40_000
N_FOLDS = 5
SEED = 2025


def make_folds_random(seed: int = SEED) -> List[List[int]]:
    """Assign Animal IDs 1..59 into five mutually exclusive folds."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1, 60, dtype=np.int64)
    rng.shuffle(ids)

    sizes = [12, 12, 12, 12, 11]
    folds: List[List[int]] = []
    start = 0
    for sz in sizes:
        folds.append(sorted(ids[start : start + sz].tolist()))
        start += sz
    return folds


def flush_shard(out_dir: Path, shard_idx: int, x_list: list, y_list: list) -> int:
    """Save accumulated windows for a fold as NumPy shards and clear buffers."""
    if not x_list:
        return shard_idx

    x_arr = np.stack(x_list, axis=0).astype(np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)

    np.save(out_dir / f"X_{shard_idx:03d}.npy", x_arr)
    np.save(out_dir / f"y_{shard_idx:03d}.npy", y_arr)

    x_list.clear()
    y_list.clear()
    return shard_idx + 1


def check_clean_out_dir(out_dir: Path) -> None:
    """Reject reusing an output directory that already contains shard files."""
    if not out_dir.exists():
        return
    existing = [
        p
        for pat in ("fold*/X_*.npy", "fold*/y_*.npy", "X_*.npy", "y_*.npy")
        for p in sorted(out_dir.glob(pat))
    ]
    if existing:
        raise FileExistsError(
            f"Output directory '{out_dir}' already contains shard files (e.g., {existing[0]}). "
            "Use a new or empty output directory to avoid mixing old and new shards."
        )


def preprocess(input_file: Path, out_dir: Path, seed: int = SEED) -> None:
    """Segment continuous single-behavior sequences into 10-s windows by Animal ID."""
    if not input_file.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    check_clean_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = make_folds_random(seed)

    fold_of_animal = {int(a): k for k, group in enumerate(folds) for a in group}
    fold_dirs = []
    for k in range(N_FOLDS):
        d = out_dir / f"fold{k}"
        d.mkdir(parents=True, exist_ok=True)
        fold_dirs.append(d)
        with open(d / "animals.txt", "w", encoding="utf-8") as f:
            f.write(f"fold{k}\n")
            f.write("animal_ids:\n")
            f.write(",".join(map(str, folds[k])) + "\n")

    buffers = [
        {"X": [], "y": [], "shard": 0, "class_counts": np.zeros(5, dtype=np.int64), "total_windows": 0}
        for _ in range(N_FOLDS)
    ]
    animal_window_counts = {a: 0 for a in range(1, 60)}
    seq_buf = {}

    with open(input_file, "r", encoding="utf-8", errors="replace") as f:
        total_nonempty_lines = sum(1 for ln in f if ln.strip())

    rows_parsed = 0
    dropped_na = 0
    dropped_filter = 0
    rows_kept = 0

    reader = pd.read_csv(
        input_file,
        header=None,
        sep=",",
        engine="python",
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
    )

    for chunk in tqdm(reader, desc="Streaming raw data"):
        rows_parsed += len(chunk)
        chunk.columns = ["time", "animal_id", "behavior", "behavior_num", "ax", "ay", "az", "sequence_num"]
        for col in ("animal_id", "sequence_num", "behavior_num", "ax", "ay", "az"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

        n_before_na = len(chunk)
        chunk = chunk.dropna(subset=["animal_id", "sequence_num", "behavior_num", "ax", "ay", "az"])
        dropped_na += n_before_na - len(chunk)

        chunk["animal_id"] = chunk["animal_id"].astype(int)
        chunk["sequence_num"] = chunk["sequence_num"].astype(int)
        chunk["behavior_num"] = chunk["behavior_num"].astype(int)

        n_before_filter = len(chunk)
        chunk = chunk[chunk["animal_id"].between(1, 59) & chunk["behavior_num"].isin(ORIG_TO_NEW_LABEL)]
        dropped_filter += n_before_filter - len(chunk)
        rows_kept += len(chunk)

        if chunk.empty:
            continue

        touched = set()
        for a, s, bnum, ax, ay, az in chunk[["animal_id", "sequence_num", "behavior_num", "ax", "ay", "az"]].itertuples(
            index=False, name=None
        ):
            k = fold_of_animal.get(a)
            if k is None:
                continue
            y = ORIG_TO_NEW_LABEL[bnum]
            key = (k, a, s)
            obj = seq_buf.get(key)
            if obj is None:
                obj = {"label": y, "rows": [], "next_start": 0}
                seq_buf[key] = obj
            elif obj["label"] != y:
                raise ValueError(f"Mixed behavior labels inside sequence_num={s} for animal_id={a}.")
            obj["rows"].append((ax, ay, az))
            touched.add(key)

        for key in touched:
            obj = seq_buf[key]
            rows = obj["rows"]
            y = obj["label"]
            k, a, _ = key

            start = obj["next_start"]
            length = len(rows)
            while start + WINDOW <= length:
                win = np.asarray(rows[start : start + WINDOW], dtype=np.float32)
                buffers[k]["X"].append(win)
                buffers[k]["y"].append(y)
                buffers[k]["class_counts"][y] += 1
                buffers[k]["total_windows"] += 1
                animal_window_counts[a] += 1
                start += STRIDE

                if len(buffers[k]["X"]) >= MAX_WINDOWS_PER_SHARD:
                    buffers[k]["shard"] = flush_shard(
                        fold_dirs[k], buffers[k]["shard"], buffers[k]["X"], buffers[k]["y"]
                    )

            obj["next_start"] = start
            drop_before = max(0, start - WINDOW)
            if drop_before > 0:
                del rows[:drop_before]
                obj["next_start"] -= drop_before

    for k in range(N_FOLDS):
        buffers[k]["shard"] = flush_shard(
            fold_dirs[k], buffers[k]["shard"], buffers[k]["X"], buffers[k]["y"]
        )
        counts = buffers[k]["class_counts"]
        total = int(buffers[k]["total_windows"])
        with open(fold_dirs[k] / "stats.txt", "w", encoding="utf-8") as f:
            f.write(f"fold{k}\n")
            f.write(f"total_windows={total}\n")
            for c, cname in enumerate(LABEL_NAMES):
                f.write(f"{cname}={int(counts[c])}\n")

    skipped_bad_csv = max(0, total_nonempty_lines - rows_parsed)
    zero_animals = [a for a, cnt in sorted(animal_window_counts.items()) if cnt == 0]
    total_all = sum(int(b["total_windows"]) for b in buffers)
    print(
        f"Rows (non-empty={total_nonempty_lines}, skipped_bad_csv={skipped_bad_csv}, "
        f"dropped_na={dropped_na}, dropped_filter={dropped_filter}, kept={rows_kept})"
    )
    print(f"Done. Total windows: {total_all} across {59 - len(zero_animals)} animals.")
    if zero_animals:
        print(f"Animals with 0 complete windows: {zero_animals}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess CabriTrack raw data into 5 Animal-ID folds.")
    parser.add_argument("--input_file", type=Path, required=True, help="Path to raw CabriTrack txt/csv file.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory for fold0..fold4.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for Animal-ID fold assignment.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess(args.input_file, args.out_dir, seed=args.seed)
