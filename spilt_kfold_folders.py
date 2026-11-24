import os
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

DATA_PATH = "./data/Final-DataPaper-Horn.txt"
OUT_ROOT = Path("./output/kfold5_folders")

ORIG_TO_NEW_LABEL = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
label_names = [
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


def make_folds_random(seed: int = 2025):
    rng = np.random.default_rng(seed)
    ids = np.arange(1, 60, dtype=np.int64)
    rng.shuffle(ids)

    sizes = [12, 12, 12, 12, 11]
    folds = []
    s = 0
    for k, sz in enumerate(sizes):
        folds.append(sorted(ids[s:s + sz].tolist()))
        s += sz
    return folds


def flush_shard(out_dir: Path, shard_idx: int, X_list, y_list, m_list):
    if not X_list:
        return shard_idx

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    meta = np.asarray(m_list, dtype=np.int32)

    np.save(out_dir / f"X_{shard_idx:03d}.npy", X)
    np.save(out_dir / f"y_{shard_idx:03d}.npy", y)
    np.save(out_dir / f"meta_{shard_idx:03d}.npy", meta)

    print(f"[SAVE] {out_dir.name} shard {shard_idx:03d}: X={X.shape} y={y.shape} meta={meta.shape}")

    X_list.clear()
    y_list.clear()
    m_list.clear()
    return shard_idx + 1


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    folds = make_folds_random(SEED)

    fold_of_animal = {}
    for k, group in enumerate(folds):
        for a in group:
            fold_of_animal[int(a)] = k

    fold_dirs = []
    for k in range(N_FOLDS):
        d = OUT_ROOT / f"fold{k}"
        d.mkdir(parents=True, exist_ok=True)
        fold_dirs.append(d)

        with open(d / "animals.txt", "w", encoding="utf-8") as f:
            f.write(f"fold{k}\n")
            f.write("animal_ids:\n")
            f.write(",".join(map(str, folds[k])) + "\n")

    buffers = []
    for k in range(N_FOLDS):
        buffers.append({
            "X": [], "y": [], "m": [],
            "shard": 0,
            "class_counts": np.zeros(5, dtype=np.int64),
            "total_windows": 0
        })

    seq_buf = {}

    reader = pd.read_csv(
        DATA_PATH,
        header=None,
        sep=",",
        engine="python",
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
    )

    for ci, chunk in enumerate(tqdm(reader, desc="Streaming raw data (chunks)"), 1):
        chunk.columns = ["time", "animal_id", "behavior", "behavior_num", "ax", "ay", "az", "sequence_num"]

        chunk["animal_id"] = pd.to_numeric(chunk["animal_id"], errors="coerce")
        chunk["sequence_num"] = pd.to_numeric(chunk["sequence_num"], errors="coerce")
        chunk["behavior_num"] = pd.to_numeric(chunk["behavior_num"], errors="coerce")
        chunk = chunk.dropna(subset=["animal_id", "sequence_num", "behavior_num", "ax", "ay", "az"])

        chunk["animal_id"] = chunk["animal_id"].astype(int)
        chunk["sequence_num"] = chunk["sequence_num"].astype(int)
        chunk["behavior_num"] = chunk["behavior_num"].astype(int)

        chunk = chunk[chunk["animal_id"].between(1, 59)]
        chunk = chunk[chunk["behavior_num"].isin(ORIG_TO_NEW_LABEL.keys())]

        if len(chunk) == 0:
            continue

        chunk = chunk[["animal_id", "sequence_num", "behavior_num", "ax", "ay", "az"]]

        touched = set()

        for a, s, bnum, ax, ay, az in chunk.itertuples(index=False, name=None):
            k = fold_of_animal.get(a, None)
            if k is None:
                continue
            y = ORIG_TO_NEW_LABEL[bnum]
            key = (k, a, s)
            obj = seq_buf.get(key)
            if obj is None:
                obj = {"label": y, "rows": [], "next_start": 0}
                seq_buf[key] = obj
            obj["rows"].append((ax, ay, az))
            touched.add(key)

        for key in touched:
            obj = seq_buf[key]
            rows = obj["rows"]
            y = obj["label"]
            k, a, s = key

            start = obj.get("next_start", 0)
            L = len(rows)

            while start + WINDOW <= L:
                win = np.asarray(rows[start:start + WINDOW], dtype=np.float32)
                buffers[k]["X"].append(win)
                buffers[k]["y"].append(y)
                buffers[k]["m"].append((a, s, start))

                buffers[k]["class_counts"][y] += 1
                buffers[k]["total_windows"] += 1

                start += STRIDE

                if len(buffers[k]["X"]) >= MAX_WINDOWS_PER_SHARD:
                    buffers[k]["shard"] = flush_shard(
                        fold_dirs[k], buffers[k]["shard"],
                        buffers[k]["X"], buffers[k]["y"], buffers[k]["m"]
                    )

            obj["next_start"] = start

            drop_before = max(0, obj["next_start"] - WINDOW)
            if drop_before > 0:
                del rows[:drop_before]
                obj["next_start"] -= drop_before

        if ci % 5 == 0:
            active = len(seq_buf)
            print(f"Processed chunks={ci} | active sequences buffered={active}")

    print("\n>>> Flush remaining buffers...")
    for k in range(N_FOLDS):
        buffers[k]["shard"] = flush_shard(
            fold_dirs[k], buffers[k]["shard"],
            buffers[k]["X"], buffers[k]["y"], buffers[k]["m"]
        )

    for k in range(N_FOLDS):
        d = fold_dirs[k]
        counts = buffers[k]["class_counts"]
        total = int(buffers[k]["total_windows"])
        with open(d / "stats.txt", "w", encoding="utf-8") as f:
            f.write(f"fold{k}\n")
            f.write(f"total_windows={total}\n")
            for c in range(5):
                f.write(f"{label_names[c]}={int(counts[c])}\n")

    print("\n==================== DONE (5 folds) ====================")
    print("OUT_ROOT:", str(OUT_ROOT))
    print("WINDOW:", WINDOW, "STRIDE:", STRIDE)
    for k in range(N_FOLDS):
        print(f"\nfold{k} animals:", folds[k])
        print("  total_windows:", int(buffers[k]["total_windows"]))
        for c in range(5):
            print(f"  {label_names[c]:<20s}: {int(buffers[k]['class_counts'][c])}")


if __name__ == "__main__":
    main()