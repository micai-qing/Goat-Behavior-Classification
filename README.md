# Goat Behavior Classification with Horn-Mounted Accelerometers

Code repository accompanying the manuscript *"Goat behavior classification with horn-mounted accelerometers"*.

## Repository Structure

All scripts are standalone programs with exact filenames matching the commands below (ensure no browser download suffixes such as `(1)` remain):

- `preprocess.py`: Animal-ID-wise five-fold partitioning (`seed=2025`, `S2 Table`) and non-overlapping 10-s (`250` samples at `25 Hz`) window segmentation within single-behavior sequences.
- `train_proposed.py`: **Proposed model** — `CNN-BiLSTM-Attention + Focal Loss` (`Tables 3, 4, 6; Fig 6B; S1, S3, S4 Tables`).
- `train_cnn_bilstm_attn_ce.py`: **Ablation (Attention only)** — `CNN-BiLSTM + Attention + CE` (`Table 6; S1, S3 Tables`).
- `train_cnn_bilstm_focal.py`: **Ablation (Focal Loss only)** — `CNN-BiLSTM + Focal Loss` (`Table 6; S1, S3 Tables`).
- `train_cnn_bilstm.py`: **Backbone / Ablation baseline** — `CNN-BiLSTM + CE` (`Tables 3, 5, 6; S1, S3 Tables`).
- `train_smote_ce.py`: **SMOTE baseline** — `CNN-BiLSTM-Attention + SMOTE + CE` (`Table 3; Fig 6A; S1 Table`).
- `train_1d_cnn.py`: **1D CNN baseline** — `1D CNN + CE` (`Tables 3, 5; S1 Table`).
- `train_cnn_lstm.py`: **CNN-LSTM baseline** — `CNN-LSTM + CE` (`Tables 3, 5; S1 Table`).
- `train_rf.py`: **Random Forest baseline** on 60-D handcrafted features (`Table 3; S1 Table`).
- `train_svm.py`: **Linear SVM baseline** on 60-D handcrafted features (`Table 3; S1 Table`).
- `wilcoxon_test.py`: Exploratory two-sided exact paired Wilcoxon signed-rank test on matched held-out test folds `0–4` (`S1 Table`).

## Requirements

- Python 3.10
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset & Input Format

1. Download the public **CabriTrack** dataset (version 2.2) from Recherche Data Gouv: <https://doi.org/10.57745/CYF9QW>.
2. Place `Final-DataPaper-Horn.txt` at a local path such as `./data/Final-DataPaper-Horn.txt`.
3. **Input specification (`Final-DataPaper-Horn.txt`):**
   - Headerless (`header=None`), comma-separated (`,`), 8 columns in exact order:
     `time, animal_id, behavior, behavior_num, ax, ay, az, sequence_num`
   - Behavior label mapping (`behavior_num -> class_id`):
     - `1 -> 0` (`Displacement`)
     - `2 -> 1` (`Grazing`)
     - `3 -> 2` (`Ruminating_Chewing`)
     - `4 -> 3` (`Other`)
     - `5 -> 4` (`Resting`)
   - Windows (`250` samples, stride `250`) are extracted sequentially according to original file row order within each `(animal_id, sequence_num)` sequence without crossing sequence boundaries.
   - `preprocess.py` prints counts of skipped malformed CSV lines, dropped NaN rows, and dropped out-of-scope ID/label rows, and refuses to write into an output directory that already contains `X_*.npy` or `y_*.npy` shards.
4. **Expected CabriTrack verification counts (Section 2.3, `S2 Table`):**
   - `59` animal IDs assigned across `fold0`–`fold4` (`seed=2025`), with **Animal 36** yielding `0` complete windows.
   - **`43,057` complete 10-s windows across `58` animals**.

> **Validation fold selection (`S2 Table`):** Following the execution order `test_fold = 4, 3, 2, 1, 0`, each deep-learning outer iteration selects the last non-test fold as validation (`val_fold = 3` when `test_fold = 4`; `val_fold = 4` otherwise), keeping training, validation, and test animals strictly disjoint.

## Running Experiments (Copy-Paste Quickstart)

Assume the repository root contains `./data/Final-DataPaper-Horn.txt`, preprocessed folds will be written to `./folds`, and outputs will be saved under `./outputs/`:

### 1. Preprocess & Partition Into 5 Animal-ID Folds (`S2 Table`)

```bash
python preprocess.py --input_file ./data/Final-DataPaper-Horn.txt --out_dir ./folds
```

### 2. Proposed Model (`Tables 3, 4, 6; Fig 6B; S1, S3, S4`)

```bash
python train_proposed.py --data_dir ./folds --out_dir ./outputs/proposed
```

### 3. Component Ablation Variants (`Table 6; S1, S3; Tables 3, 5` for Backbone)

```bash
python train_cnn_bilstm_attn_ce.py --data_dir ./folds --out_dir ./outputs/ablation_attn_ce
python train_cnn_bilstm_focal.py --data_dir ./folds --out_dir ./outputs/ablation_bilstm_focal
python train_cnn_bilstm.py --data_dir ./folds --out_dir ./outputs/ablation_bilstm_ce
```

### 4. Temporal & SMOTE Baselines (`Tables 3, 5; Fig 6A; S1`)

```bash
python train_1d_cnn.py --data_dir ./folds --out_dir ./outputs/cnn_ce
python train_cnn_lstm.py --data_dir ./folds --out_dir ./outputs/cnn_lstm_ce
python train_smote_ce.py --data_dir ./folds --out_dir ./outputs/smote_ce
```

### 5. Machine-Learning Baselines (`Table 3; S1`)

```bash
python train_rf.py --data_dir ./folds --out_dir ./outputs/rf
python train_svm.py --data_dir ./folds --out_dir ./outputs/svm
```

### 6. Exploratory Paired Wilcoxon Comparison (`S1 Table`)

```bash
python wilcoxon_test.py --proposed ./outputs/proposed/summary.json --baseline ./outputs/smote_ce/summary.json
```

## Outputs Written to `--out_dir`

Each experiment script writes five files to `--out_dir`:

- `confusion_matrix.png`: 5-fold averaged row-normalized confusion matrix.
- `summary.json`: Experiment configuration, parameter count (deep learning), per-fold metrics/matrices, and 5-fold mean ± SD summary.
- `cv_summary.csv`: Fold-wise overall metrics and split schedule (`S1–S2 Tables`). Note that `val_fold`, `best_epoch`, and `best_val_macro_f1` columns are written only by the deep-learning scripts (classical ML scripts tune hyperparameters via inner 3-fold CV across the 4 non-test folds).
- `cv_per_class_summary.csv`: 5-fold mean ± SD per-class precision, recall, F1, and total support (`Table 4`, `S3 Table`).
- `cv_fold_per_class.csv`: Per-fold class-wise metrics (`S4 Table`).

> Optional flag `--save_ckpt` in deep-learning scripts also saves the best validation checkpoint (`best_cv*_test_fold*.pt`) for each fold.

## Hyperparameters & Reproducibility

- **Fold assignment seed:** `2025` (`numpy.random.default_rng(2025)`)
- **Training random seed:** `42` (`Python`, `NumPy`, `PyTorch`, `scikit-learn`, `SMOTE`)
