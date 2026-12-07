from pathlib import Path
import shutil

SOURCE = Path(r"D:\47\472\New-Papers\Anemia_Paper\Experiments\Outputs\_Section4_Collected_Files")
DEST = Path(r"D:\47\472\New-Papers\Anemia_Paper\Experiments\Outputs\_Section4_Compact_Files")

KEEP_EXT = {".csv", ".json", ".txt", ".md", ".xlsx", ".xls", ".png", ".jpg", ".jpeg", ".svg", ".pdf"}

EXCLUDE_NAME_KEYWORDS = [
    "patch_", "thermal_normalized", "thermal_texture",
    "rgb_", "hsv_", "lab_", "texture_", "original",
    "representation", "representations"
]

KEEP_NAME_KEYWORDS = [
    "summary", "report", "metric", "metrics", "performance", "result", "results",
    "comparison", "benchmark", "validation", "holdout", "repeated", "cv",
    "cross", "fold", "roc", "pr", "confusion", "auc", "ablation",
    "distillation", "teacher", "student", "knowledge", "contrastive",
    "finetune", "fine_tune", "progressive", "checkpoint", "threshold",
    "prediction", "feature", "statistical", "effect", "cohen", "rbf", "svm"
]

def should_keep(path: Path) -> bool:
    name = path.name.lower()
    full = str(path).lower()

    if path.suffix.lower() not in KEEP_EXT:
        return False

    if any(k in name for k in EXCLUDE_NAME_KEYWORDS):
        return False

    return any(k in full for k in KEEP_NAME_KEYWORDS)

def safe_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
        return dst

    stem, suffix = dst.stem, dst.suffix
    i = 2
    while True:
        new_dst = dst.with_name(f"{stem}__{i}{suffix}")
        if not new_dst.exists():
            shutil.copy2(src, new_dst)
            return new_dst
        i += 1

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source folder not found: {SOURCE}")

    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)

    copied = []

    for src in SOURCE.rglob("*"):
        if src.is_file() and should_keep(src):
            rel = src.relative_to(SOURCE)
            dst = DEST / rel
            copied_path = safe_copy(src, dst)
            copied.append((src, copied_path))

    index = DEST / "_compact_collection_index.txt"
    with index.open("w", encoding="utf-8") as f:
        f.write(f"Source: {SOURCE}\n")
        f.write(f"Destination: {DEST}\n")
        f.write(f"Total copied files: {len(copied)}\n\n")
        for src, dst in copied:
            f.write(f"SRC: {src}\nDST: {dst}\n\n")

    print(f"Done. Copied {len(copied)} compact files.")
    print(f"Compact folder: {DEST}")
    print(f"Index file: {index}")

if __name__ == "__main__":
    main()