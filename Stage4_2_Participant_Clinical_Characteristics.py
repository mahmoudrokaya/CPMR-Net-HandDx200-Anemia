from pathlib import Path
import re
import numpy as np
import pandas as pd


# ============================================================
# PATHS — consistent with the original project scripts
# ============================================================

DATA_DIR = Path(r"D:\47\472\New-Papers\Anemia_Paper\Data")

OUTPUT_DIR = Path(
    r"D:\47\472\New-Papers\Anemia_Paper\Outputs"
) / "Stage4_2_Participant_Clinical_Characteristics"

TABLES_DIR = OUTPUT_DIR / "tables"
REPORTS_DIR = OUTPUT_DIR / "reports"

for directory in [OUTPUT_DIR, TABLES_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

ANEMIA_FILE = DATA_DIR / "FILES" / "FINAL_anemia_ml.csv"
NORMAL_FILE = DATA_DIR / "FILES" / "FINAL_normal_ml.csv"

# The script checks both common locations used by HandDx-200.
CLINICAL_DIR_CANDIDATES = [
    DATA_DIR / "Clinical",
    DATA_DIR / "HandDx-200" / "Clinical",
]

VITALS_FILE_NAMES = ["VITALS.csv", "vitals.csv"]
LAB_FILE_NAMES = ["LAB_TEST.csv", "LAB_TESTS.csv", "lab_test.csv", "lab_tests.csv"]


# ============================================================
# TARGET VARIABLES AND COLUMN ALIASES
# ============================================================

VARIABLES = {
    "Hemoglobin (g/dL)": [
        "hemoglobin", "haemoglobin", "hgb", "hb"
    ],
    "BMI (kg/m²)": [
        "bmi", "body mass index"
    ],
    "Systolic blood pressure (mmHg)": [
        "systolic blood pressure", "systolic bp", "sbp", "systolic"
    ],
    "Diastolic blood pressure (mmHg)": [
        "diastolic blood pressure", "diastolic bp", "dbp", "diastolic"
    ],
    "Fasting blood glucose (mg/dL)": [
        "fasting blood glucose", "fasting glucose",
        "random blood glucose", "blood glucose", "glucose"
    ],
    "HbA1c (%)": [
        "hba1c", "hb a1c", "glycated hemoglobin", "glycated haemoglobin"
    ],
    "Total cholesterol (mg/dL)": [
        "total cholesterol", "cholesterol total", "t cholesterol", "cholesterol"
    ],
    "HDL cholesterol (mg/dL)": [
        "hdl cholesterol", "hdl-c", "hdl c", "hdl"
    ],
    "LDL cholesterol (mg/dL)": [
        "ldl cholesterol", "ldl-c", "ldl c", "ldl"
    ],
    "Triglycerides (mg/dL)": [
        "triglycerides", "triglyceride", "tg"
    ],
}

ID_ALIASES = [
    "participant_id", "participant id", "participantid",
    "patient_id", "patient id", "patientid",
    "subject_id", "subject id", "subjectid",
    "pid", "id"
]


# ============================================================
# HELPERS
# ============================================================

def safe_read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV using common encodings."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def normalize_name(name: str) -> str:
    """Normalize column names for robust matching."""
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def locate_file(directory_candidates, filename_candidates) -> Path:
    """Find the first matching clinical file."""
    for directory in directory_candidates:
        for filename in filename_candidates:
            path = directory / filename
            if path.exists():
                return path

    searched = [
        str(directory / filename)
        for directory in directory_candidates
        for filename in filename_candidates
    ]
    raise FileNotFoundError(
        "Could not locate the required clinical file. Checked:\n- "
        + "\n- ".join(searched)
    )


def find_column(df: pd.DataFrame, aliases, variable_name: str) -> str:
    """
    Match an exact normalized alias first, then a token-contained alias.
    Raises a clear error when no reliable match is found.
    """
    normalized_columns = {col: normalize_name(col) for col in df.columns}
    normalized_aliases = [normalize_name(alias) for alias in aliases]

    # Exact normalized match
    for alias in normalized_aliases:
        matches = [col for col, norm in normalized_columns.items() if norm == alias]
        if len(matches) == 1:
            return matches[0]

    # Whole-token/phrase containment match
    candidates = []
    for alias in normalized_aliases:
        pattern = rf"(^| ){re.escape(alias)}( |$)"
        for col, norm in normalized_columns.items():
            if re.search(pattern, norm):
                candidates.append(col)

    candidates = list(dict.fromkeys(candidates))

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        raise KeyError(
            f"Could not identify the column for '{variable_name}'.\n"
            f"Available columns:\n{list(df.columns)}"
        )

    raise KeyError(
        f"Ambiguous columns for '{variable_name}': {candidates}. "
        "Please keep only the correct alias in VARIABLES."
    )


def standardize_participant_id(series: pd.Series) -> pd.Series:
    """
    Standardize IDs such as P1, P001, 1, or '001' to P001 where possible.
    Non-numeric IDs are uppercased and stripped.
    """
    def convert(value):
        if pd.isna(value):
            return np.nan
        text = str(value).strip().upper()
        match = re.fullmatch(r"P?0*(\d+)", text)
        if match:
            return f"P{int(match.group(1)):03d}"
        return text

    return series.map(convert)


def to_numeric_clean(series: pd.Series) -> pd.Series:
    """
    Convert clinical columns to numeric, removing common unit text and
    converting decimal commas when necessary.
    """
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
        .str.replace(r"[^0-9eE+\-.]", "", regex=True)
        .replace({"": np.nan, ".": np.nan, "-": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def summarize(series: pd.Series) -> dict:
    """Return n, missing, mean, SD, median, quartiles, and range."""
    x = pd.to_numeric(series, errors="coerce").dropna()
    if x.empty:
        return {
            "n": 0, "missing": int(series.isna().sum()),
            "mean": np.nan, "sd": np.nan,
            "median": np.nan, "q1": np.nan, "q3": np.nan,
            "min": np.nan, "max": np.nan
        }

    return {
        "n": int(x.size),
        "missing": int(series.size - x.size),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if x.size > 1 else np.nan,
        "median": float(x.median()),
        "q1": float(x.quantile(0.25)),
        "q3": float(x.quantile(0.75)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def format_mean_sd(summary: dict) -> str:
    if summary["n"] == 0:
        return "NA"
    return f'{summary["mean"]:.1f} ± {summary["sd"]:.1f}'


# ============================================================
# LOAD CLASS MEMBERSHIP FILES
# ============================================================

for required_file in [ANEMIA_FILE, NORMAL_FILE]:
    if not required_file.exists():
        raise FileNotFoundError(f"Missing class file: {required_file}")

anemia_df = safe_read_csv(ANEMIA_FILE)
normal_df = safe_read_csv(NORMAL_FILE)

anemia_id_col = find_column(anemia_df, ID_ALIASES, "participant ID in anemia file")
normal_id_col = find_column(normal_df, ID_ALIASES, "participant ID in normal file")

class_df = pd.concat(
    [
        pd.DataFrame({
            "participant_id": standardize_participant_id(anemia_df[anemia_id_col]),
            "group": "Anemia",
        }),
        pd.DataFrame({
            "participant_id": standardize_participant_id(normal_df[normal_id_col]),
            "group": "Normal",
        }),
    ],
    ignore_index=True,
)

if class_df["participant_id"].isna().any():
    raise ValueError("Missing participant IDs were found in the class files.")

duplicate_ids = class_df[class_df["participant_id"].duplicated(keep=False)]
if not duplicate_ids.empty:
    raise ValueError(
        "Duplicated participant IDs were found across the class files:\n"
        + duplicate_ids.to_string(index=False)
    )


# ============================================================
# LOAD AND MERGE CLINICAL FILES
# ============================================================

VITALS_FILE = locate_file(CLINICAL_DIR_CANDIDATES, VITALS_FILE_NAMES)
LAB_FILE = locate_file(CLINICAL_DIR_CANDIDATES, LAB_FILE_NAMES)

vitals_df = safe_read_csv(VITALS_FILE)
lab_df = safe_read_csv(LAB_FILE)

vitals_id_col = find_column(vitals_df, ID_ALIASES, "participant ID in VITALS.csv")
lab_id_col = find_column(lab_df, ID_ALIASES, "participant ID in LAB_TEST.csv")

vitals_df = vitals_df.rename(columns={vitals_id_col: "participant_id"})
lab_df = lab_df.rename(columns={lab_id_col: "participant_id"})

vitals_df["participant_id"] = standardize_participant_id(vitals_df["participant_id"])
lab_df["participant_id"] = standardize_participant_id(lab_df["participant_id"])

if vitals_df["participant_id"].duplicated().any():
    raise ValueError("VITALS.csv contains duplicate participant IDs.")
if lab_df["participant_id"].duplicated().any():
    raise ValueError("LAB_TEST.csv contains duplicate participant IDs.")

clinical_df = vitals_df.merge(
    lab_df,
    on="participant_id",
    how="outer",
    validate="one_to_one",
    suffixes=("_vitals", "_lab"),
)

analysis_df = class_df.merge(
    clinical_df,
    on="participant_id",
    how="left",
    validate="one_to_one",
)

missing_clinical = analysis_df.loc[
    analysis_df.drop(columns=["participant_id", "group"]).isna().all(axis=1),
    ["participant_id", "group"],
]

missing_clinical.to_csv(
    TABLES_DIR / "participants_missing_all_clinical_data.csv",
    index=False,
)


# ============================================================
# IDENTIFY AND STANDARDIZE TARGET VARIABLES
# ============================================================

column_mapping_rows = []

for target_name, aliases in VARIABLES.items():
    source_col = find_column(analysis_df, aliases, target_name)
    analysis_df[target_name] = to_numeric_clean(analysis_df[source_col])

    column_mapping_rows.append({
        "target_variable": target_name,
        "source_column": source_col,
        "non_missing_n": int(analysis_df[target_name].notna().sum()),
        "missing_n": int(analysis_df[target_name].isna().sum()),
    })

column_mapping = pd.DataFrame(column_mapping_rows)
column_mapping.to_csv(
    TABLES_DIR / "clinical_variable_column_mapping.csv",
    index=False,
)


# ============================================================
# SUMMARY STATISTICS
# ============================================================

summary_rows = []
manuscript_rows = []

group_definitions = [
    ("Overall", analysis_df),
    ("Anemia", analysis_df.loc[analysis_df["group"] == "Anemia"]),
    ("Normal", analysis_df.loc[analysis_df["group"] == "Normal"]),
]

for variable in VARIABLES:
    row_for_manuscript = {"Characteristic": f"{variable}, mean ± SD"}

    for group_name, group_data in group_definitions:
        stats = summarize(group_data[variable])

        summary_rows.append({
            "variable": variable,
            "group": group_name,
            **stats,
            "mean_sd": format_mean_sd(stats),
        })

        row_for_manuscript[group_name] = format_mean_sd(stats)
        row_for_manuscript[f"{group_name}_n"] = stats["n"]

    manuscript_rows.append(row_for_manuscript)

summary_long = pd.DataFrame(summary_rows)
summary_long.to_csv(
    TABLES_DIR / "clinical_characteristics_detailed_summary.csv",
    index=False,
)

manuscript_table = pd.DataFrame(manuscript_rows)[
    [
        "Characteristic",
        "Overall",
        "Anemia",
        "Normal",
        "Overall_n",
        "Anemia_n",
        "Normal_n",
    ]
]

manuscript_table.to_csv(
    TABLES_DIR / "participant_characteristics_manuscript_table.csv",
    index=False,
)


# ============================================================
# DATA QUALITY CHECKS
# ============================================================

expected_counts = {"Overall": 198, "Anemia": 65, "Normal": 133}
actual_counts = {
    "Overall": int(len(analysis_df)),
    "Anemia": int((analysis_df["group"] == "Anemia").sum()),
    "Normal": int((analysis_df["group"] == "Normal").sum()),
}

count_check = pd.DataFrame([
    {
        "group": group,
        "expected_n": expected_counts[group],
        "actual_n": actual_counts[group],
        "matches_expected": expected_counts[group] == actual_counts[group],
    }
    for group in expected_counts
])

count_check.to_csv(TABLES_DIR / "participant_count_check.csv", index=False)

analysis_df[
    ["participant_id", "group"] + list(VARIABLES.keys())
].to_csv(
    TABLES_DIR / "participant_level_clinical_analysis_data.csv",
    index=False,
)


# ============================================================
# TEXT REPORT
# ============================================================

report_lines = [
    "Stage 4.2 — Participant Clinical Characteristics",
    "=" * 58,
    "",
    f"Class files:",
    f"  Anemia: {ANEMIA_FILE}",
    f"  Normal: {NORMAL_FILE}",
    f"Clinical files:",
    f"  Vitals: {VITALS_FILE}",
    f"  Laboratory: {LAB_FILE}",
    "",
    "Participant counts:",
    f"  Overall: {actual_counts['Overall']}",
    f"  Anemia: {actual_counts['Anemia']}",
    f"  Normal: {actual_counts['Normal']}",
    "",
    "Manuscript-ready results:",
]

for _, row in manuscript_table.iterrows():
    report_lines.append(
        f"  {row['Characteristic']}: "
        f"Overall {row['Overall']}; "
        f"Anemia {row['Anemia']}; "
        f"Normal {row['Normal']}"
    )

report_lines.extend([
    "",
    "Notes:",
    "  1. Values are reported as mean ± sample standard deviation.",
    "  2. Group labels are taken from FINAL_anemia_ml.csv and FINAL_normal_ml.csv.",
    "  3. Clinical variables are merged by participant ID.",
    "  4. Review clinical_variable_column_mapping.csv to confirm every matched source column.",
])

(REPORTS_DIR / "participant_characteristics_report.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)


# ============================================================
# CONSOLE OUTPUT
# ============================================================

print("\nParticipant characteristics calculated successfully.\n")
print(manuscript_table.to_string(index=False))
print(f"\nResults saved to: {OUTPUT_DIR}")
