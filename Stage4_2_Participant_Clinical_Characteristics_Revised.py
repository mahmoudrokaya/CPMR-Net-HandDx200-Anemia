from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, shapiro, ttest_ind
except ImportError as exc:
    raise ImportError(
        "This script requires scipy. Install it using: pip install scipy"
    ) from exc


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# All required input files are located in this folder.
INPUT_DIR = Path(r"D:\47\472\New-Papers\Anemia_Paper\Data\FILES")

# Output folder follows the same project structure used by the original codes.
OUTPUT_DIR = (
    Path(r"D:\47\472\New-Papers\Anemia_Paper\Outputs")
    / "Stage4_2_Participant_Clinical_Characteristics"
)

TABLES_DIR = OUTPUT_DIR / "tables"
REPORTS_DIR = OUTPUT_DIR / "reports"

for folder in (OUTPUT_DIR, TABLES_DIR, REPORTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. INPUT FILES
# ============================================================

ANEMIA_FILE = INPUT_DIR / "FINAL_anemia_ml.csv"
NORMAL_FILE = INPUT_DIR / "FINAL_normal_ml.csv"
LAB_FILE = INPUT_DIR / "LAB_TEST.csv"
VITALS_FILE = INPUT_DIR / "VITALS.csv"

# Optional files. They are checked but are not required for the requested table.
DATA_DICTIONARY_FILE = INPUT_DIR / "DATA_DICTIONARY.csv"
SKIN_TONE_FILE = INPUT_DIR / "handdx_ita_skin_tone.csv"


# ============================================================
# 3. EXACT SOURCE COLUMNS
# ============================================================

CLINICAL_VARIABLES = {
    "Hemoglobin (g/dL)": ("Hemoglobin_gdL", "lab"),
    "BMI (kg/m²)": ("BMI_kgm2", "vitals"),
    "Systolic blood pressure (mmHg)": ("Systolic_BP_mmHg", "vitals"),
    "Diastolic blood pressure (mmHg)": ("Diastolic_BP_mmHg", "vitals"),
    "Fasting blood glucose (mg/dL)": ("Fasting_Glucose_mgdL", "vitals"),
    "HbA1c (%)": ("HbA1c_pct", "lab"),
    "Total cholesterol (mg/dL)": ("Total_Cholesterol_mgdL", "lab"),
    "HDL cholesterol (mg/dL)": ("HDL_Cholesterol_mgdL", "lab"),
    "LDL cholesterol (mg/dL)": ("LDL_Cholesterol_mgdL", "lab"),
    "Triglycerides (mg/dL)": ("Triglycerides_mgdL", "lab"),
}


# ============================================================
# 4. UTILITY FUNCTIONS
# ============================================================

def read_csv_checked(path: Path) -> pd.DataFrame:
    """Read a required CSV file and raise a clear error if it is absent."""
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found:\n{path}")

    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def standardize_participant_id(series: pd.Series) -> pd.Series:
    """
    Convert participant identifiers such as 1, 001, P1, or P001 to P001.
    """
    def convert(value):
        if pd.isna(value):
            return np.nan

        text = str(value).strip().upper()

        if text.startswith("P"):
            text = text[1:]

        try:
            return f"P{int(float(text)):03d}"
        except ValueError:
            return str(value).strip().upper()

    return series.map(convert)


def require_columns(df: pd.DataFrame, columns, file_name: str) -> None:
    """Confirm that all expected columns are present."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(
            f"{file_name} is missing the following required columns:\n{missing}\n\n"
            f"Available columns:\n{list(df.columns)}"
        )


def numeric_summary(series: pd.Series) -> dict:
    """Calculate descriptive statistics for one continuous variable."""
    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "n": 0,
            "missing": int(len(series)),
            "mean": np.nan,
            "sd": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
        }

    return {
        "n": int(values.size),
        "missing": int(len(series) - values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else np.nan,
        "median": float(values.median()),
        "q1": float(values.quantile(0.25)),
        "q3": float(values.quantile(0.75)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def format_mean_sd(stats: dict) -> str:
    """Format a result as mean ± standard deviation."""
    if stats["n"] == 0:
        return "NA"
    return f'{stats["mean"]:.2f} ± {stats["sd"]:.2f}'


def format_median_iqr(stats: dict) -> str:
    """Format a result as median [interquartile range]."""
    if stats["n"] == 0:
        return "NA"
    return f'{stats["median"]:.2f} [{stats["q1"]:.2f}–{stats["q3"]:.2f}]'


def normality_p_value(series: pd.Series) -> float:
    """
    Return the Shapiro–Wilk normality-test p-value.
    For more than 5,000 observations, use the first 5,000 non-missing values.
    """
    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.size < 3:
        return np.nan

    values = values.iloc[:5000]
    return float(shapiro(values).pvalue)


def compare_continuous(anemia_values: pd.Series, normal_values: pd.Series) -> dict:
    """
    Select Welch's independent-samples t-test when both groups pass the
    Shapiro–Wilk normality test; otherwise use the Mann–Whitney U test.
    """
    anemia = pd.to_numeric(anemia_values, errors="coerce").dropna()
    normal = pd.to_numeric(normal_values, errors="coerce").dropna()

    if len(anemia) < 2 or len(normal) < 2:
        return {
            "test": "Not calculated",
            "p_value": np.nan,
            "anemia_normality_p": np.nan,
            "normal_normality_p": np.nan,
            "reporting_format": "mean ± SD",
        }

    anemia_normality_p = normality_p_value(anemia)
    normal_normality_p = normality_p_value(normal)

    both_normal = (
        not np.isnan(anemia_normality_p)
        and not np.isnan(normal_normality_p)
        and anemia_normality_p >= 0.05
        and normal_normality_p >= 0.05
    )

    if both_normal:
        result = ttest_ind(anemia, normal, equal_var=False, nan_policy="omit")
        return {
            "test": "Welch independent-samples t-test",
            "p_value": float(result.pvalue),
            "anemia_normality_p": anemia_normality_p,
            "normal_normality_p": normal_normality_p,
            "reporting_format": "mean ± SD",
        }

    result = mannwhitneyu(anemia, normal, alternative="two-sided")
    return {
        "test": "Mann–Whitney U test",
        "p_value": float(result.pvalue),
        "anemia_normality_p": anemia_normality_p,
        "normal_normality_p": normal_normality_p,
        "reporting_format": "median [IQR]",
    }


def format_p_value(p_value: float) -> str:
    """Format p-values for a manuscript table."""
    if pd.isna(p_value):
        return "NA"
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.3f}"


def categorical_n_percent(count: int, denominator: int) -> str:
    """Format a categorical value as n (%)."""
    if denominator == 0:
        return "NA"
    return f"{count} ({100.0 * count / denominator:.1f}%)"


# ============================================================
# 5. LOAD INPUT DATA
# ============================================================

anemia_raw = read_csv_checked(ANEMIA_FILE)
normal_raw = read_csv_checked(NORMAL_FILE)
lab = read_csv_checked(LAB_FILE)
vitals = read_csv_checked(VITALS_FILE)

require_columns(
    anemia_raw,
    ["participant_id", "Sex", "Age"],
    ANEMIA_FILE.name,
)
require_columns(
    normal_raw,
    ["participant_id", "Sex", "Age"],
    NORMAL_FILE.name,
)
require_columns(
    lab,
    ["Participant_ID"] + [
        source_column
        for source_column, source_file in CLINICAL_VARIABLES.values()
        if source_file == "lab"
    ],
    LAB_FILE.name,
)
require_columns(
    vitals,
    [
        "Participant_ID",
        "Age_years",
        "Sex",
    ] + [
        source_column
        for source_column, source_file in CLINICAL_VARIABLES.values()
        if source_file == "vitals"
    ],
    VITALS_FILE.name,
)


# ============================================================
# 6. CREATE THE GROUP-MEMBERSHIP TABLE
# ============================================================

anemia_group = anemia_raw[["participant_id", "Sex", "Age"]].copy()
anemia_group["Group"] = "Anemia"

normal_group = normal_raw[["participant_id", "Sex", "Age"]].copy()
normal_group["Group"] = "Normal"

group_data = pd.concat(
    [anemia_group, normal_group],
    ignore_index=True,
)

group_data["Participant_ID"] = standardize_participant_id(
    group_data["participant_id"]
)

group_data = group_data.drop(columns=["participant_id"])
group_data = group_data.rename(
    columns={
        "Sex": "Sex_group_file",
        "Age": "Age_group_file",
    }
)

if group_data["Participant_ID"].duplicated().any():
    duplicates = group_data.loc[
        group_data["Participant_ID"].duplicated(keep=False),
        ["Participant_ID", "Group"],
    ]
    raise ValueError(
        "Duplicate participant IDs were found in the anemia/normal files:\n"
        + duplicates.to_string(index=False)
    )


# ============================================================
# 7. PREPARE AND MERGE LABORATORY AND VITALS DATA
# ============================================================

lab = lab.copy()
vitals = vitals.copy()

lab["Participant_ID"] = standardize_participant_id(lab["Participant_ID"])
vitals["Participant_ID"] = standardize_participant_id(vitals["Participant_ID"])

if lab["Participant_ID"].duplicated().any():
    raise ValueError("LAB_TEST.csv contains duplicate participant IDs.")

if vitals["Participant_ID"].duplicated().any():
    raise ValueError("VITALS.csv contains duplicate participant IDs.")

merged = (
    group_data
    .merge(
        vitals,
        on="Participant_ID",
        how="left",
        validate="one_to_one",
    )
    .merge(
        lab,
        on="Participant_ID",
        how="left",
        validate="one_to_one",
    )
)

# Standardize the principal demographic variables.
merged["Age"] = pd.to_numeric(merged["Age_years"], errors="coerce")
merged["Sex"] = merged["Sex"].astype(str).str.strip().str.upper()

# Confirm that age and sex agree with the group files.
merged["Age_match"] = (
    pd.to_numeric(merged["Age_group_file"], errors="coerce")
    == merged["Age"]
)

merged["Sex_match"] = (
    merged["Sex_group_file"].astype(str).str.strip().str.upper()
    == merged["Sex"]
)

demographic_mismatches = merged.loc[
    (~merged["Age_match"]) | (~merged["Sex_match"]),
    [
        "Participant_ID",
        "Group",
        "Age_group_file",
        "Age_years",
        "Sex_group_file",
        "Sex",
        "Age_match",
        "Sex_match",
    ],
]

demographic_mismatches.to_csv(
    TABLES_DIR / "demographic_consistency_check.csv",
    index=False,
)


# ============================================================
# 8. PARTICIPANT-COUNT CHECK
# ============================================================

expected_counts = {
    "Overall": 198,
    "Anemia": 65,
    "Normal": 133,
}

actual_counts = {
    "Overall": int(len(merged)),
    "Anemia": int((merged["Group"] == "Anemia").sum()),
    "Normal": int((merged["Group"] == "Normal").sum()),
}

count_check = pd.DataFrame(
    [
        {
            "Group": group_name,
            "Expected_n": expected_counts[group_name],
            "Actual_n": actual_counts[group_name],
            "Matches_expected": (
                expected_counts[group_name] == actual_counts[group_name]
            ),
        }
        for group_name in expected_counts
    ]
)

count_check.to_csv(
    TABLES_DIR / "participant_count_check.csv",
    index=False,
)

if not count_check["Matches_expected"].all():
    raise ValueError(
        "Participant counts do not match the expected cohort sizes.\n"
        + count_check.to_string(index=False)
    )


# ============================================================
# 9. BUILD THE MANUSCRIPT TABLE
# ============================================================

overall = merged
anemia = merged.loc[merged["Group"] == "Anemia"]
normal = merged.loc[merged["Group"] == "Normal"]

manuscript_rows = []
detailed_rows = []


# ----------------------------
# Age
# ----------------------------

age_test = compare_continuous(anemia["Age"], normal["Age"])

age_overall = numeric_summary(overall["Age"])
age_anemia = numeric_summary(anemia["Age"])
age_normal = numeric_summary(normal["Age"])

if age_test["reporting_format"] == "median [IQR]":
    age_overall_text = format_median_iqr(age_overall)
    age_anemia_text = format_median_iqr(age_anemia)
    age_normal_text = format_median_iqr(age_normal)
    age_label = "Age (years), median [IQR]"
else:
    age_overall_text = format_mean_sd(age_overall)
    age_anemia_text = format_mean_sd(age_anemia)
    age_normal_text = format_mean_sd(age_normal)
    age_label = "Age (years), mean ± SD"

manuscript_rows.append(
    {
        "Characteristic": age_label,
        "Overall (n=198)": age_overall_text,
        "Anemia (n=65)": age_anemia_text,
        "Normal (n=133)": age_normal_text,
        "P-value": format_p_value(age_test["p_value"]),
        "Statistical test": age_test["test"],
    }
)


# ----------------------------
# Sex
# ----------------------------

sex_table = pd.crosstab(merged["Group"], merged["Sex"]).reindex(
    index=["Anemia", "Normal"],
    columns=["M", "F"],
    fill_value=0,
)

if (sex_table.values < 5).any():
    sex_p = float(fisher_exact(sex_table.values)[1])
    sex_test = "Fisher's exact test"
else:
    sex_p = float(chi2_contingency(sex_table.values, correction=False)[1])
    sex_test = "Pearson chi-square test"

for sex_code, sex_name in [("M", "Male"), ("F", "Female")]:
    overall_count = int((overall["Sex"] == sex_code).sum())
    anemia_count = int((anemia["Sex"] == sex_code).sum())
    normal_count = int((normal["Sex"] == sex_code).sum())

    manuscript_rows.append(
        {
            "Characteristic": f"{sex_name}, n (%)",
            "Overall (n=198)": categorical_n_percent(
                overall_count, len(overall)
            ),
            "Anemia (n=65)": categorical_n_percent(
                anemia_count, len(anemia)
            ),
            "Normal (n=133)": categorical_n_percent(
                normal_count, len(normal)
            ),
            "P-value": format_p_value(sex_p) if sex_code == "M" else "",
            "Statistical test": sex_test if sex_code == "M" else "",
        }
    )


# ----------------------------
# Anemia prevalence
# ----------------------------

manuscript_rows.append(
    {
        "Characteristic": "Anemia prevalence, n (%)",
        "Overall (n=198)": categorical_n_percent(len(anemia), len(overall)),
        "Anemia (n=65)": categorical_n_percent(len(anemia), len(anemia)),
        "Normal (n=133)": categorical_n_percent(0, len(normal)),
        "P-value": "—",
        "Statistical test": "Not applicable",
    }
)


# ----------------------------
# Clinical variables
# ----------------------------

for manuscript_name, (source_column, source_file) in CLINICAL_VARIABLES.items():
    merged[source_column] = pd.to_numeric(
        merged[source_column],
        errors="coerce",
    )

    comparison = compare_continuous(
        anemia[source_column],
        normal[source_column],
    )

    overall_stats = numeric_summary(overall[source_column])
    anemia_stats = numeric_summary(anemia[source_column])
    normal_stats = numeric_summary(normal[source_column])

    if comparison["reporting_format"] == "median [IQR]":
        characteristic_label = f"{manuscript_name}, median [IQR]"
        overall_text = format_median_iqr(overall_stats)
        anemia_text = format_median_iqr(anemia_stats)
        normal_text = format_median_iqr(normal_stats)
    else:
        characteristic_label = f"{manuscript_name}, mean ± SD"
        overall_text = format_mean_sd(overall_stats)
        anemia_text = format_mean_sd(anemia_stats)
        normal_text = format_mean_sd(normal_stats)

    manuscript_rows.append(
        {
            "Characteristic": characteristic_label,
            "Overall (n=198)": overall_text,
            "Anemia (n=65)": anemia_text,
            "Normal (n=133)": normal_text,
            "P-value": format_p_value(comparison["p_value"]),
            "Statistical test": comparison["test"],
        }
    )

    for group_name, stats in [
        ("Overall", overall_stats),
        ("Anemia", anemia_stats),
        ("Normal", normal_stats),
    ]:
        detailed_rows.append(
            {
                "Variable": manuscript_name,
                "Source_file": (
                    LAB_FILE.name if source_file == "lab"
                    else VITALS_FILE.name
                ),
                "Source_column": source_column,
                "Group": group_name,
                **stats,
                "Mean_SD": format_mean_sd(stats),
                "Median_IQR": format_median_iqr(stats),
                "Selected_reporting_format": comparison["reporting_format"],
                "Statistical_test": comparison["test"],
                "P_value": comparison["p_value"],
                "Anemia_Shapiro_p": comparison["anemia_normality_p"],
                "Normal_Shapiro_p": comparison["normal_normality_p"],
            }
        )


manuscript_table = pd.DataFrame(manuscript_rows)
detailed_summary = pd.DataFrame(detailed_rows)


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

manuscript_table.to_csv(
    TABLES_DIR / "Table_1_Participant_Characteristics.csv",
    index=False,
)

detailed_summary.to_csv(
    TABLES_DIR / "Participant_Characteristics_Detailed_Statistics.csv",
    index=False,
)

merged_output_columns = [
    "Participant_ID",
    "Group",
    "Age",
    "Sex",
] + [source_column for source_column, _ in CLINICAL_VARIABLES.values()]

merged[merged_output_columns].to_csv(
    TABLES_DIR / "Participant_Level_Clinical_Data_Merged.csv",
    index=False,
)

missingness_rows = []
for manuscript_name, (source_column, source_file) in CLINICAL_VARIABLES.items():
    for group_name, subset in [
        ("Overall", overall),
        ("Anemia", anemia),
        ("Normal", normal),
    ]:
        missingness_rows.append(
            {
                "Variable": manuscript_name,
                "Source_column": source_column,
                "Group": group_name,
                "Available_n": int(subset[source_column].notna().sum()),
                "Missing_n": int(subset[source_column].isna().sum()),
                "Total_n": int(len(subset)),
            }
        )

pd.DataFrame(missingness_rows).to_csv(
    TABLES_DIR / "Clinical_Data_Missingness.csv",
    index=False,
)


# ============================================================
# 11. TEXT REPORT
# ============================================================

report_lines = [
    "Stage 4.2 — Participant Clinical Characteristics",
    "=" * 60,
    "",
    "Input folder:",
    str(INPUT_DIR),
    "",
    "Input files:",
    f"- {ANEMIA_FILE.name}",
    f"- {NORMAL_FILE.name}",
    f"- {LAB_FILE.name}",
    f"- {VITALS_FILE.name}",
    "",
    "Participant counts:",
    f"- Overall: {actual_counts['Overall']}",
    f"- Anemia: {actual_counts['Anemia']}",
    f"- Normal: {actual_counts['Normal']}",
    "",
    "Manuscript-ready Table 1:",
    manuscript_table.to_string(index=False),
    "",
    "Notes:",
    "1. Continuous variables are reported as mean ± SD when both groups",
    "   pass the Shapiro–Wilk normality test; otherwise they are reported",
    "   as median [IQR].",
    "2. Welch's independent-samples t-test is used for normally distributed",
    "   variables; the Mann–Whitney U test is used otherwise.",
    "3. Sex is reported as n (%) and compared using the Pearson chi-square",
    "   test or Fisher's exact test where required.",
    "4. Anemia prevalence is descriptive and is not assigned a p-value.",
    "5. All clinical and laboratory data are merged using Participant_ID.",
]

(REPORTS_DIR / "Participant_Characteristics_Report.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("\nParticipant-characteristics analysis completed successfully.\n")
print(manuscript_table.to_string(index=False))
print(f"\nOutputs saved in:\n{OUTPUT_DIR}")
