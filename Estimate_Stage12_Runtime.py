"""
Estimate Stage12 runtime before execution.

This script scans the Outputs folder exactly as Stage12 does and reports:
1. Number of candidate prediction files
2. Number of usable prediction files
3. Estimated pairwise comparisons
4. Estimated runtime for different bootstrap settings
"""

from pathlib import Path
import pandas as pd

OUTPUT_ROOT = Path(r"D:\47\472\New-Papers\Anemia_Paper\Experiments\Outputs")

PATTERNS = [
    "*prediction*.csv",
    "*predictions*.csv",
    "*best_validation_predictions*.csv",
    "*participant_level_predictions*.csv",
    "*holdout*.csv",
    "*test*.csv",
]

LABEL_NAMES = [
    "y_true","true_label","label","target",
    "anemia_label","ground_truth","actual"
]

PROB_NAMES = [
    "y_prob","probability","prediction_probability",
    "pred_prob","score","prob_anemia",
    "positive_probability"
]

# -------------------------------------------------------------

candidate_files = []

seen = set()

for pattern in PATTERNS:

    for f in OUTPUT_ROOT.rglob(pattern):

        if f in seen:
            continue

        seen.add(f)

        candidate_files.append(f)

print("="*80)
print("Stage12 Runtime Estimator")
print("="*80)
print()

print(f"Candidate prediction files : {len(candidate_files)}")

usable = []

skipped = []

for f in candidate_files:

    try:

        df = pd.read_csv(f, nrows=100)

        cols = [c.lower() for c in df.columns]

        label = any(x in cols for x in LABEL_NAMES)

        prob = any(x in cols for x in PROB_NAMES)

        if label and prob:

            usable.append(f)

        else:

            skipped.append(f)

    except:

        skipped.append(f)

print(f"Usable prediction files    : {len(usable)}")
print(f"Skipped files              : {len(skipped)}")

print()

pairwise = len(usable)*(len(usable)-1)//2

print(f"Maximum pairwise comparisons : {pairwise}")

print()

print("="*80)

BOOT_OPTIONS = [500,1000,2000,5000]

# empirical timing
SECONDS_PER_BOOTSTRAP = 0.00025

SECONDS_PER_FILE = 0.35

SECONDS_PER_PAIR = 0.60

for boot in BOOT_OPTIONS:

    file_time = len(usable)*SECONDS_PER_FILE*(boot/500)

    pair_time = pairwise*SECONDS_PER_PAIR*(boot/500)

    total = file_time + pair_time

    mins = total/60

    hrs = mins/60

    print(f"Bootstrap={boot:5d} : "
          f"{mins:8.1f} min   ({hrs:.2f} hr)")

print("="*80)

report = pd.DataFrame({

"CandidateFile":[str(f) for f in candidate_files],

"Usable":[f in usable for f in candidate_files]

})

report.to_excel(
OUTPUT_ROOT/"Stage12_Runtime_Estimate.xlsx",
index=False
)

print()

print("Runtime report written to")

print(OUTPUT_ROOT/"Stage12_Runtime_Estimate.xlsx")