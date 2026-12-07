"""
Collect the exact files needed to regenerate
Figures 4–6 and Tables 4–7.

Author: ChatGPT
"""

from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(r"D:\47\472\New-Papers\Anemia_Paper\Experiments\Outputs")
DEST = ROOT / "_Paper_Final_Evidence"

# -------------------------------------------------------
# Files required
# -------------------------------------------------------

TARGETS = {

"Figure4_Table4":{

"keywords":[
"model_performance_summary",
"performance_summary",
"benchmark",
"ml_performance",
"overallfeature"
],

"extensions":[".csv",".xlsx"]

},

"Figure5_Table5":{

"keywords":[
"stage10",
"development",
"comparison",
"summary",
"performance_summary",
"validation",
"best_model",
"progressive",
"contrastive",
"knowledge"
],

"extensions":[".csv",".xlsx"]

},

"Figure6_Table7":{

"keywords":[
"stage11",
"decision",
"audit",
"verification",
"scientific",
"comparison",
"summary",
"conservative"
],

"extensions":[".csv",".xlsx"]

}

}

# -------------------------------------------------------
# helper
# -------------------------------------------------------

def score_file(path, keywords):

    txt = str(path).lower()

    score = 0

    for k in keywords:

        if k.lower() in txt:

            score += 10

    # prefer tables folders

    if "table" in txt:
        score += 4

    if "tables" in txt:
        score += 4

    if "summary" in txt:
        score += 5

    if "final" in txt:
        score += 3

    if "stage11" in txt:
        score += 2

    if "stage10" in txt:
        score += 2

    return score

# -------------------------------------------------------
# search
# -------------------------------------------------------

DEST.mkdir(exist_ok=True)

records=[]

for name,info in TARGETS.items():

    candidates=[]

    for f in ROOT.rglob("*"):

        if not f.is_file():
            continue

        if f.suffix.lower() not in info["extensions"]:
            continue

        s=score_file(f,info["keywords"])

        if s>0:

            candidates.append((s,f))

    candidates.sort(reverse=True,key=lambda x:x[0])

    outfolder=DEST/name
    outfolder.mkdir(exist_ok=True)

    # keep best 10 only

    for s,f in candidates[:10]:

        dst=outfolder/f.name

        if not dst.exists():

            shutil.copy2(f,dst)

        records.append({

        "Category":name,

        "Score":s,

        "File":f.name,

        "Source":str(f),

        })

# -------------------------------------------------------
# report
# -------------------------------------------------------

df=pd.DataFrame(records)

report=DEST/"Selected_Evidence_Report.xlsx"

with pd.ExcelWriter(report) as writer:

    df.to_excel(writer,index=False)

print()

print("="*70)
print("Finished")
print("="*70)

print()

print("Evidence Folder")

print(DEST)

print()

print("Report")

print(report)

print()

for c in df.Category.unique():

    print(c,len(df[df.Category==c]))