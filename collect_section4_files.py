from pathlib import Path
import shutil
import re

ROOT = Path(r"D:\47\472\New-Papers\Anemia_Paper\Experiments\Outputs")
DEST = ROOT / "_Section4_Collected_Files"

GROUPS = {
    "01_dataset_verification": [
        "audit", "inventory", "integrity", "thermal", "decode", "participant", "metadata"
    ],
    "02_handcrafted_benchmark": [
        "handcrafted", "feature", "statistical", "effect", "cohen", "mann", "ttest",
        "redund", "nonredund", "rbf", "svm", "classical", "benchmark", "stage6"
    ],
    "03_cpmrnet_validation_results": [
        "stage10l", "stage10x", "stage10y", "stage10z", "cpmr", "validation",
        "best_checkpoint", "prediction", "threshold"
    ],
    "04_ablation_and_model_development": [
        "ablation", "rgb_only", "thermal", "fusion", "attention", "specialist",
        "frozen", "mobilenet", "resnet", "encoder", "embedding", "stage10r",
        "stage10s", "stage10t", "stage10u"
    ],
    "05_progressive_finetuning": [
        "contrastive", "pretrain", "fine", "finetune", "progressive", "stage10x"
    ],
    "06_knowledge_distillation": [
        "distillation", "teacher", "student", "kd", "stage10z"
    ],
    "07_holdout_and_repeated_cv": [
        "holdout", "test", "repeated", "cross", "cv", "fold", "5x5", "stage10p",
        "stage10xd", "conservative"
    ],
    "08_figures_and_curves": [
        "roc", "pr_curve", "precision_recall", "confusion", "plot", "figure",
        ".png", ".jpg", ".jpeg", ".svg", ".pdf"
    ],
    "09_summary_tables": [
        "summary", "performance", "metrics", "comparison", "results", "table"
    ],
}

EXTENSIONS = {
    ".csv", ".xlsx", ".xls", ".json", ".txt", ".md",
    ".png", ".jpg", ".jpeg", ".svg", ".pdf",
    ".pkl", ".joblib"
}

def normalize(text: str) -> str:
    return text.lower().replace("-", "_").replace(" ", "_")

def matches_group(path: Path, keywords):
    text = normalize(str(path.relative_to(ROOT)))
    return any(normalize(k) in text for k in keywords)

def safe_copy(src: Path, dst_folder: Path):
    dst_folder.mkdir(parents=True, exist_ok=True)
    dst = dst_folder / src.name

    if dst.exists():
        stem, suffix = src.stem, src.suffix
        i = 2
        while True:
            new_dst = dst_folder / f"{stem}__{i}{suffix}"
            if not new_dst.exists():
                dst = new_dst
                break
            i += 1

    shutil.copy2(src, dst)
    return dst

def main():
    if not ROOT.exists():
        raise FileNotFoundError(f"Root folder not found: {ROOT}")

    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)

    all_files = [
        p for p in ROOT.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and DEST.name not in p.parts
    ]

    copied_log = []
    copied_sources = set()

    for group_name, keywords in GROUPS.items():
        group_dir = DEST / group_name
        for f in all_files:
            if matches_group(f, keywords):
                copied = safe_copy(f, group_dir)
                copied_log.append((group_name, f, copied))
                copied_sources.add(f)

    # Put unmatched but potentially useful result files in a final folder
    other_dir = DEST / "10_other_possible_results"
    for f in all_files:
        if f not in copied_sources:
            text = normalize(str(f.relative_to(ROOT)))
            if any(k in text for k in ["result", "metric", "output", "report", "stage"]):
                copied = safe_copy(f, other_dir)
                copied_log.append(("10_other_possible_results", f, copied))

    # Write index
    index_file = DEST / "_collection_index.txt"
    with index_file.open("w", encoding="utf-8") as out:
        out.write(f"Collected Section 4 candidate files from:\n{ROOT}\n\n")
        out.write(f"Destination:\n{DEST}\n\n")
        out.write(f"Total copied files: {len(copied_log)}\n\n")
        for group, src, dst in copied_log:
            out.write(f"[{group}]\n")
            out.write(f"SRC: {src}\n")
            out.write(f"DST: {dst}\n\n")

    print(f"Done. Copied {len(copied_log)} files.")
    print(f"Collected folder: {DEST}")
    print(f"Index file: {index_file}")

if __name__ == "__main__":
    main()