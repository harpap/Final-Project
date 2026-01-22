#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
End-to-end preprocessing for the household datasets.

What it does:
- Loads train/test feature tables and train ground-truth
- Merges train features with the target on hhid
- Drops non-feature / leakage-like columns (ids are kept separately)
- Cleans common text encodings (Yes/No, Urban/Rural) and fixes numeric dtypes
- Creates new engineered features (ratios, shares, log transforms, aggregates)
- Imputes missing values
- Encodes categorical variables (One-Hot) with unknown-category handling
- (Optional) scales numeric features
- Saves:
    - processed X_train/X_test as sparse .npz
    - y_train as .npy
    - train/test ids as .csv
    - fitted preprocessor as joblib
    - a small JSON report

Example:
python preprocess.py \
  --train_features /data/charis_datasets/finalpr/train_hh_features.csv \
  --train_gt /data/charis_datasets/finalpr/train_hh_gt.csv \
  --test_features /data/charis_datasets/finalpr/test_hh_features.csv \
  --out_dir /data/charis_datasets/finalpr/processed \
  --log_target \
  --scale_numeric
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse
import inspect
ohe_params = inspect.signature(OneHotEncoder).parameters
HAS_SPARSE_OUTPUT = "sparse_output" in ohe_params
print("OneHotEncoder supports sparse_output:", HAS_SPARSE_OUTPUT)
YES_NO_MAP = {
    "Yes": 1, "No": 0,
    "yes": 1, "no": 0,
    "Y": 1, "N": 0,
    "True": 1, "False": 0,
    True: 1, False: 0
}

URBAN_RURAL_MAP = {
    "Urban": 1, "Rural": 0,
    "urban": 1, "rural": 0
}

ACCESS_MAP = {
    "Access": 1, "No access": 0,
    "access": 1, "no access": 0,
    "No Access": 0, "NO ACCESS": 0
}

OWNER_MAP = {
    "Owner": 1, "Not owner": 0,
    "owner": 1, "not owner": 0,
    "Not Owner": 0
}

EMPLOYED_MAP = {
    "Employed": 1, "Not employed": 0,
    "employed": 1, "not employed": 0,
    "Not Employed": 0
}

MALE_FEMALE_MAP = {
    "Male": 1, "Female": 0,
    "male": 1, "female": 0,
    "M": 1, "F": 0,
    "m": 1, "f": 0
}

FEATURE_DESC_PATH = Path("/data/charis_datasets/finalpr/feature_descriptions.csv")
FEATURE_VALUE_DESC_PATH = Path("/data/charis_datasets/finalpr/feature_value_descriptions.csv")

_feat = pd.read_csv(FEATURE_DESC_PATH)
_fval = pd.read_csv(FEATURE_VALUE_DESC_PATH)

# Storage type per variable
_storage = _feat.set_index("Variable name")["Storage type"].astype(str).to_dict()

# Ο,τι εχει value-labels στο feature_value_descriptions -> treat as categorical (ακομα κι αν ειναι byte/int)
CATEGORICAL_CODED = set(_fval["Variable name"].unique())

# Ο,τι ειναι str* στο storage type -> categorical string
CATEGORICAL_STRING = {k for k, v in _storage.items() if v.startswith("str")}

# Numeric continuous: numeric storage types που ΔΕΝ εχουν value labels
NUMERIC_CONTINUOUS = {k for k, v in _storage.items() if not v.startswith("str")} - CATEGORICAL_CODED

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_features", type=str, required=True)
    ap.add_argument("--train_gt", type=str, required=True)
    ap.add_argument("--test_features", type=str, required=True)

    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--log_target", action="store_true",
                    help="If set, y = log(cons_ppp17).")
    ap.add_argument("--scale_numeric", action="store_true",
                    help="If set, applies StandardScaler to numeric features.")
    return ap.parse_args()


def _coerce_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize_common_text_values(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, standardize null-like strings."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})
    return df


def map_binary_columns(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """
    Convert common binary string columns to 0/1:
    - Yes/No, Y/N, True/False
    - Urban/Rural
    - Access/No access
    - Owner/Not owner
    - Employed/Not employed
    - Male/Female (column-name aware, mainly for 'male')
    """
    df = df.copy()

    # sets για γρηγορο membership check
    YESNO_SET = set(["Yes", "No", "yes", "no", "Y", "N", "True", "False"])
    UR_SET    = set(["Urban", "Rural", "urban", "rural"])
    ACCESS_SET = set(["Access", "No access", "access", "no access", "No Access", "NO ACCESS"])
    OWNER_SET  = set(["Owner", "Not owner", "owner", "not owner", "Not Owner"])
    EMP_SET    = set(["Employed", "Not employed", "employed", "not employed", "Not Employed"])
    MF_SET     = set(["Male", "Female", "male", "female", "M", "F", "m", "f"])

    mapped_cols = []
    leftover_binary = []

    for c in df.columns:
        if df[c].dtype != object:
            continue

        uniq = set(df[c].dropna().unique().tolist())

        # 1) Yes/No family
        if uniq and uniq.issubset(YESNO_SET):
            df[c] = df[c].map(YES_NO_MAP).astype("float32")
            mapped_cols.append(c)
            continue
        # 2) Urban/Rural family
        if uniq and uniq.issubset(UR_SET):
            df[c] = df[c].map(URBAN_RURAL_MAP).astype("float32")
            mapped_cols.append(c)
            continue
        # 3) Access/No access
        if uniq and uniq.issubset(ACCESS_SET):
            df[c] = df[c].map(ACCESS_MAP).astype("float32")
            mapped_cols.append(c)
            continue
        # 4) Owner/Not owner
        if uniq and uniq.issubset(OWNER_SET):
            df[c] = df[c].map(OWNER_MAP).astype("float32")
            mapped_cols.append(c)
            continue
        # 5) Employed/Not employed
        if uniq and uniq.issubset(EMP_SET):
            df[c] = df[c].map(EMPLOYED_MAP).astype("float32")
            mapped_cols.append(c)
            continue
        # 6) Male/Female (column-name aware)
        # Μονο αν το column name υποδηλωνει οτι ειναι indicator "male"
        if (c.lower() in ["male", "is_male"]) and uniq and uniq.issubset(MF_SET):
            df[c] = df[c].map(MALE_FEMALE_MAP).astype("float32")
            mapped_cols.append(c)
            continue
        # collect leftover 2-valued object columns for reporting
        if df[c].nunique(dropna=True) == 2:
            leftover_binary.append(c)

    if verbose:
        print(f"[map_binary_columns] mapped {len(mapped_cols)} columns")
        if mapped_cols:
            print("  mapped:", mapped_cols[:40], "..." if len(mapped_cols) > 40 else "")
        if leftover_binary:
            print(f"[map_binary_columns] leftover binary-like object cols: {len(leftover_binary)}")
            for c in leftover_binary[:40]:
                vals = df[c].dropna().unique().tolist()
                print(f"  - {c}: {vals}")
            if len(leftover_binary) > 40:
                print("  ...")

    return df

def fix_dtypes(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """
    Convert only truly-continuous numeric columns (based on metadata).
    Keep coded categoricals (with value labels) as categorical (do NOT to_numeric).
    """
    df = df.copy()

    converted = []
    skipped_coded = []
    suspicious = []

    for c in df.columns:
        if c in NUMERIC_CONTINUOUS and df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            converted.append(c)

        # Προαιρετικο: αν μια στηλη ειναι coded-categorical αλλα ερχεται numeric, την αφηνεις ως εχει (θα παει OHE ως numeric αν δεν προσεξεις).
        # Εδω απλα κραταμε report.
        if c in CATEGORICAL_CODED and df[c].dtype != object:
            # αν ερχεται ως numeric codes, ειναι ΟΚ. Αν θες να το κανεις explicit category, μπορεις να το κανεις αργοτερα.
            skipped_coded.append(c)

        # Ελεγχος: object στηλη που metadata λεει continuous numeric, αλλα δεν μετατρεπεται σωστα
        if c in NUMERIC_CONTINUOUS and df[c].dtype == object:
            suspicious.append(c)

    # region* (αν δεν υπαρχει στα metadata, κρατα το legacy behavior)
    for c in df.columns:
        if c.startswith("region") and c not in CATEGORICAL_CODED and df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            converted.append(c)

    if verbose:
        print("[fix_dtypes] converted to numeric:", converted[:40], "..." if len(converted) > 40 else "")
        # Αυτο ειναι το βασικο: ελεγχεις αν κατι ειναι object και επρεπε να γινει numeric αλλα δεν εγινε (π.χ. λογω περιεργων strings)
        if suspicious:
            print("[fix_dtypes] WARNING: still object but expected numeric:", suspicious[:40])

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering:
    - log1p utilities, per-capita utilities
    - household composition shares
    - aggregate consumed* indicators
    - compact region index (argmax of region one-hots)
    """
    df = df.copy()

    # Harmonize household size column name
    if "hsize" not in df.columns and "hhsize" in df.columns:
        df["hsize"] = df["hhsize"]

    if "utl_exp_ppp17" in df.columns:
        df["log_utl_exp_ppp17"] = np.log1p(df["utl_exp_ppp17"])
        if "hsize" in df.columns:
            denom = df["hsize"].replace({0: np.nan})
            df["utl_exp_pc_ppp17"] = df["utl_exp_ppp17"] / denom
            df["log_utl_exp_pc_ppp17"] = np.log1p(df["utl_exp_pc_ppp17"])

    if "hsize" in df.columns:
        denom = df["hsize"].replace({0: np.nan})
        for col in ["num_children", "num_children_0_5", "num_children_6_14",
                    "num_elderly", "num_adult", "num_adult_15_59"]:
            if col in df.columns:
                df[f"{col}_share"] = df[col] / denom

    consumed_cols = [c for c in df.columns if c.startswith("consumed")]
    if consumed_cols:
        for c in consumed_cols:
            if df[c].dtype == object:
                df[c] = df[c].map(YES_NO_MAP).astype("float32")
        df["consumed_count"] = df[consumed_cols].sum(axis=1, skipna=True)
        df["consumed_share"] = df["consumed_count"] / float(len(consumed_cols))

    region_cols = [c for c in df.columns if c.startswith("region")]
    if region_cols:
        arr = df[region_cols].to_numpy(dtype=float)
        df["region_idx"] = np.nan
        mask = np.isfinite(arr).any(axis=1) & (np.nansum(arr, axis=1) > 0)
        df.loc[mask, "region_idx"] = np.nanargmax(arr[mask], axis=1).astype("float32")

    return df


def drop_redundant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops:
    - ID columns (kept separately)
    - leakage-like sampling identifiers (psu)
    - constant columns
    """
    df = df.copy()
    id_cols = [c for c in ["hhid", "survey_id"] if c in df.columns]
    leakage_like = [c for c in ["psu"] if c in df.columns]

    drop_cols = set(id_cols + leakage_like)

    for c in df.columns:
        if c in drop_cols:
            continue
        if df[c].nunique(dropna=True) <= 1:
            drop_cols.add(c)

    return df.drop(columns=sorted(drop_cols), errors="ignore")


def ensure_same_feature_columns(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure train/test have identical columns (and ordering)."""
    train_cols = list(train_df.columns)
    test_cols = list(test_df.columns)

    if set(train_cols) != set(test_cols):
        missing_in_test = sorted(set(train_cols) - set(test_cols))
        missing_in_train = sorted(set(test_cols) - set(train_cols))
        msg = []
        if missing_in_test:
            msg.append(f"Missing from test: {missing_in_test[:30]}{'...' if len(missing_in_test) > 30 else ''}")
        if missing_in_train:
            msg.append(f"Missing from train: {missing_in_train[:30]}{'...' if len(missing_in_train) > 30 else ''}")
        raise ValueError("Train/Test column mismatch. " + " | ".join(msg))

    test_df = test_df.reindex(columns=train_cols)
    return train_df, test_df


SPECIAL_CATEGORICAL = {"region_idx"}  # treat as categorical

def build_preprocessor_metadata(X: pd.DataFrame, scale_numeric: bool):
    # categorical by metadata
    cat_cols = []
    for c in X.columns:
        if (c in CATEGORICAL_CODED) or (c in SPECIAL_CATEGORICAL) or (X[c].dtype == object):
            cat_cols.append(c)

    # Split categorical columns by dtype to avoid mixing strings with numbers
    cat_obj_cols = [c for c in cat_cols if X[c].dtype == object]
    cat_num_cols = [c for c in cat_cols if c not in cat_obj_cols]

    # numeric continuous by metadata + engineered numerics not in cat
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler(with_mean=False)))
    num_pipe = Pipeline(steps=num_steps)

    if HAS_SPARSE_OUTPUT:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    else:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

    # object categoricals -> fill with "Missing"
    cat_obj_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", ohe),
    ])

    # numeric categoricals -> fill with numeric sentinel (e.g. -1)
    cat_num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
        ("onehot", ohe),
    ])

    transformers = [("num", num_pipe, num_cols)]
    if len(cat_obj_cols) > 0:
        transformers.append(("cat_obj", cat_obj_pipe, cat_obj_cols))
    if len(cat_num_cols) > 0:
        transformers.append(("cat_num", cat_num_pipe, cat_num_cols))

    pre = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3
    )
    return pre, num_cols, (cat_obj_cols + cat_num_cols)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load
    trX = pd.read_csv(args.train_features)
    teX = pd.read_csv(args.test_features)
    trY = pd.read_csv(args.train_gt)

    # Validate expected columns
    if "hhid" not in trX.columns or "hhid" not in teX.columns:
        raise ValueError("Expected 'hhid' in train/test features.")
    if "hhid" not in trY.columns or "cons_ppp17" not in trY.columns:
        raise ValueError("Expected 'hhid' and 'cons_ppp17' in train_gt.")

    # Merge train with target
    tr = trX.merge(trY[["hhid", "cons_ppp17"]], on="hhid", how="inner", validate="one_to_one")
    if len(tr) != len(trX):
        raise ValueError(f"After merge, train rows = {len(tr)} (expected {len(trX)}).")

    # Keep IDs separately
    tr_ids = tr[["survey_id", "hhid"]].copy() if "survey_id" in tr.columns else tr[["hhid"]].copy()
    te_ids = teX[["survey_id", "hhid"]].copy() if "survey_id" in teX.columns else teX[["hhid"]].copy()

    # Target
    y = tr["cons_ppp17"].to_numpy(dtype=np.float32)
    if args.log_target:
        if np.any(y <= 0):
            raise ValueError("Cannot log-transform target: found non-positive values.")
        y = np.log(y).astype(np.float32)

    # Separate X
    trX_only = tr.drop(columns=["cons_ppp17"])
    teX_only = teX.copy()

    # Pre-clean
    trX_only = normalize_common_text_values(trX_only)
    teX_only = normalize_common_text_values(teX_only)

    # Binary mapping + dtype fixing
    trX_only = map_binary_columns(trX_only)
    teX_only = map_binary_columns(teX_only)
    trX_only = fix_dtypes(trX_only)
    teX_only = fix_dtypes(teX_only)

    # Feature engineering
    trX_only = create_features(trX_only)
    teX_only = create_features(teX_only)

    # Drop redundant/leakage/id columns
    trX_only = drop_redundant_columns(trX_only)
    teX_only = drop_redundant_columns(teX_only)

    # Align columns
    trX_only, teX_only = ensure_same_feature_columns(trX_only, teX_only)

    # Fit/transform
    pre, num_cols, cat_cols = build_preprocessor_metadata(trX_only, scale_numeric=args.scale_numeric)
    Xtr = pre.fit_transform(trX_only)
    Xte = pre.transform(teX_only)

    # Save matrices
    Xtr = Xtr.tocsr() if sparse.issparse(Xtr) else sparse.csr_matrix(Xtr)
    Xte = Xte.tocsr() if sparse.issparse(Xte) else sparse.csr_matrix(Xte)

    sparse.save_npz(out_dir / "X_train.npz", Xtr)
    sparse.save_npz(out_dir / "X_test.npz", Xte)
    np.save(out_dir / "y_train.npy", y)

    # Save ids
    tr_ids.to_csv(out_dir / "train_ids.csv", index=False)
    te_ids.to_csv(out_dir / "test_ids.csv", index=False)

    # Save preprocessor
    dump(pre, out_dir / "preprocessor.joblib")

    # Small report
    report = {
        "n_train": int(trX_only.shape[0]),
        "n_test": int(teX_only.shape[0]),
        "n_features_input": int(trX_only.shape[1]),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "log_target": bool(args.log_target),
        "scale_numeric": bool(args.scale_numeric),
        "X_train_shape": [int(Xtr.shape[0]), int(Xtr.shape[1])],
        "X_test_shape": [int(Xte.shape[0]), int(Xte.shape[1])],
    }
    (out_dir / "preprocess_report.json").write_text(
        pd.Series(report).to_json(force_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("OK")
    print(f"Saved to: {out_dir}")
    print(f"X_train: {Xtr.shape} | X_test: {Xte.shape} | y: {y.shape}")
    print("Artifacts: X_train.npz, X_test.npz, y_train.npy, train_ids.csv, test_ids.csv, preprocessor.joblib, preprocess_report.json")


if __name__ == "__main__":
    main()
