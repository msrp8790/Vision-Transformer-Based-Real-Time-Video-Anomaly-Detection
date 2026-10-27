from pathlib import Path
from collections import Counter


DATASET_PATH = Path(
    r"C:\Users\thanu\OneDrive\Desktop\VTAD\dataset\raw\UCF-Crime"
)

# 1. Count videos in each split

print("========== DATASET SIZE ==========")

for split in ["train", "test", "valid"]:
    split_path = DATASET_PATH / split

    videos = list(split_path.glob("*"))

    print(f"{split.upper():<8}: {len(videos)} videos")

# 2. Show ALL labels

label_file = DATASET_PATH / "lable.txt"

print("\n========== ALL LABELS ==========")

if label_file.exists():

    with open(label_file, "r", encoding="utf-8", errors="ignore") as file:

        for line in file:
            line = line.strip()

            if line:
                print(line)

else:
    print("lable.txt not found!")

# 3. Analyze train/test/valid label numbers

for split in ["train", "test", "valid"]:

    file_path = DATASET_PATH / f"{split}.txt"

    print(f"\n========== {split.upper()}.TXT LABEL COUNTS ==========")

    labels = []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) >= 2:
                labels.append(parts[-1])

    counts = Counter(labels)

    for label, count in sorted(
        counts.items(),
        key=lambda x: int(x[0])
    ):
        print(f"Label {label}: {count} videos")