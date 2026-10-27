from pathlib import Path
import shutil

# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATASET = PROJECT_ROOT / "dataset" / "raw" / "UCF-Crime"
OUTPUT_DATASET = PROJECT_ROOT / "dataset"

# LABEL MAPPING

# Label 6 = Normal
NORMAL_LABEL = 6


# These labels represent abnormal activities
ANOMALY_LABELS = {
    0,   # Vandalism
    1,   # Stealing
    2,   # Shoplifting
    3,   # Shooting
    4,   # Robbery
    5,   # Roadaccidents
    12,  # Fighting
    13,  # Explosion
    15,  # Burglary
    17,  # Assault
    18,  # Arson
    19,  # Arrest
    20,  # Abuse
}

# CREATE OUTPUT FOLDERS

def create_output_folders():
    """Create folders for normal and anomaly videos."""

    for split in ["train", "test", "valid"]:

        normal_folder = OUTPUT_DATASET / split / "normal"
        anomaly_folder = OUTPUT_DATASET / split / "anomaly"

        normal_folder.mkdir(parents=True, exist_ok=True)
        anomaly_folder.mkdir(parents=True, exist_ok=True)

    print("Output folders are ready.")

# PREPARE ONE DATASET SPLIT

def prepare_split(split_name):
    """
    Read the split label file and copy videos
    into normal or anomaly folders.
    """

    label_file = RAW_DATASET / f"{split_name}.txt"
    source_folder = RAW_DATASET / split_name

    normal_count = 0
    anomaly_count = 0
    skipped_count = 0

    with open(
        label_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) < 2:
                continue

            video_name = parts[0]
            label = int(parts[1])

            source_video = source_folder / video_name

            # NORMAL

            if label == NORMAL_LABEL:

                destination_folder = (
                    OUTPUT_DATASET
                    / split_name
                    / "normal"
                )

                normal_count += 1

            # ANOMALY

            elif label in ANOMALY_LABELS:

                destination_folder = (
                    OUTPUT_DATASET
                    / split_name
                    / "anomaly"
                )

                anomaly_count += 1

            # OTHER CLASSES

            else:

                skipped_count += 1
                continue

            # Make sure the source video exists
            if not source_video.exists():

                print(
                    f"Warning: Video not found: {video_name}"
                )

                continue

            destination = destination_folder / video_name

            shutil.copy2(
                source_video,
                destination
            )

    print(f"\n{split_name.upper()} COMPLETED")
    print(f"Normal Videos   : {normal_count}")
    print(f"Anomaly Videos  : {anomaly_count}")
    print(f"Skipped Videos  : {skipped_count}")

# PREPARE COMPLETE DATASET

def prepare_dataset():

    print("Starting dataset preparation...\n")

    create_output_folders()

    for split in ["train", "test", "valid"]:

        prepare_split(split)

    print("\n===================================")
    print("Dataset preparation completed!")
    print("===================================")

# PROGRAM ENTRY POINT

if __name__ == "__main__":
    prepare_dataset()