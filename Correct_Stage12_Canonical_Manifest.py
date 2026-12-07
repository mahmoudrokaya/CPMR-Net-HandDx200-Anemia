from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

STAGE12_DIR = Path(
    r"D:\47\472\New-Papers\Anemia_Paper\Experiments\Outputs"
    r"\Stage12_Statistical_Significance_Analysis_v3"
)

MANIFEST_PATH = STAGE12_DIR / "Stage12_Canonical_Evidence_Manifest.csv"
BACKUP_PATH = STAGE12_DIR / "Stage12_Canonical_Evidence_Manifest_BeforeCorrection.csv"

TARGET_STAGE10Z_AUC = 0.7835

manifest = pd.read_csv(MANIFEST_PATH)
manifest.to_csv(BACKUP_PATH, index=False)

# ------------------------------------------------------------
# Correct RBFSVM pooled-prediction reference
# ------------------------------------------------------------

rbf_mask = manifest["model"].eq("RBFSVM")

manifest.loc[rbf_mask, "expected_reported_auc"] = 0.735933

manifest.loc[rbf_mask, "notes"] = (
    "Canonical Stage6D6B RBFSVM pooled participant-level out-of-fold "
    "predictions. Pooled ROC-AUC = 0.735933. The repeated-CV mean "
    "ROC-AUC = 0.7447 is retained separately as the principal "
    "fold-level benchmark."
)

# ------------------------------------------------------------
# Identify the Stage10Z probability column reproducing 0.7835
# ------------------------------------------------------------

z_mask = manifest["model"].eq("Stage10Z")

if z_mask.sum() != 1:
    raise RuntimeError(
        f"Expected one Stage10Z manifest row, found {z_mask.sum()}."
    )

z_index = manifest.index[z_mask][0]
z_path = Path(manifest.loc[z_index, "file_path"])
z_label_col = str(manifest.loc[z_index, "label_col"])

df = pd.read_csv(z_path, low_memory=False)

if z_label_col not in df.columns:
    raise ValueError(f"Label column not found: {z_label_col}")

y_true = pd.to_numeric(df[z_label_col], errors="coerce")

candidates = []

for column in df.columns:
    if column == z_label_col:
        continue

    values = pd.to_numeric(df[column], errors="coerce")
    valid = y_true.notna() & values.notna()

    yt = y_true[valid].astype(int)
    yp = values[valid].astype(float)

    if len(yt) < 10 or yt.nunique() != 2:
        continue

    if not yp.between(0, 1).all() or yp.nunique() <= 2:
        continue

    auc = roc_auc_score(yt, yp)

    candidates.append(
        {
            "column": column,
            "roc_auc": auc,
            "absolute_difference": abs(auc - TARGET_STAGE10Z_AUC),
        }
    )

if not candidates:
    raise RuntimeError(
        "No valid Stage10Z probability columns were found."
    )

candidate_df = (
    pd.DataFrame(candidates)
    .sort_values("absolute_difference")
    .reset_index(drop=True)
)

candidate_report = STAGE12_DIR / "Stage10Z_Probability_Column_Audit.csv"
candidate_df.to_csv(candidate_report, index=False)

best = candidate_df.iloc[0]

if best["absolute_difference"] > 0.001:
    print(candidate_df.to_string(index=False))
    raise RuntimeError(
        "No Stage10Z probability column reproduced ROC-AUC 0.7835 "
        "within ±0.001. Inspect the audit before continuing."
    )

manifest.loc[z_index, "probability_col"] = best["column"]
manifest.loc[z_index, "expected_reported_auc"] = float(best["roc_auc"])
manifest.loc[z_index, "notes"] = (
    f"Canonical Stage10Z distilled/student prediction evidence. "
    f"Selected probability column: {best['column']}. "
    f"Detected ROC-AUC = {best['roc_auc']:.6f}."
)

manifest.to_csv(MANIFEST_PATH, index=False)

print("=" * 80)
print("Canonical manifest corrected")
print("=" * 80)
print(f"RBFSVM pooled expected AUC: 0.735933")
print(
    f"Stage10Z selected column: {best['column']} | "
    f"ROC-AUC: {best['roc_auc']:.6f}"
)
print(f"Manifest: {MANIFEST_PATH}")
print(f"Backup:   {BACKUP_PATH}")
print(f"Audit:    {candidate_report}")