import sys
from pathlib import Path

import torch


# --------------------------------------------------
# Project root
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# Configuration
# --------------------------------------------------

FEATURE_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "valid"
)

EXPECTED_COUNTS = {
    "normal": 20,
    "anomaly": 103,
}

EXPECTED_SHAPE = (16, 768)


# --------------------------------------------------
# Check one class
# --------------------------------------------------

def check_class(label):

    directory = FEATURE_ROOT / label

    files = sorted(
        directory.glob("*.pt")
    )

    expected_count = (
        EXPECTED_COUNTS[label]
    )

    print(f"\n{label.upper()}")

    print(
        f"Expected files : {expected_count}"
    )

    print(
        f"Actual files   : {len(files)}"
    )

    if len(files) != expected_count:

        print("⚠️ File count mismatch!")

    else:

        print("✅ File count correct")

    invalid_shapes = []
    corrupted_files = []

    for feature_file in files:

        try:

            features = torch.load(
                feature_file,
                weights_only=True
            )

            if tuple(features.shape) != EXPECTED_SHAPE:

                invalid_shapes.append(
                    (
                        feature_file.name,
                        tuple(features.shape)
                    )
                )

        except Exception as error:

            corrupted_files.append(
                (
                    feature_file.name,
                    str(error)
                )
            )

    print(
        f"Invalid shapes : "
        f"{len(invalid_shapes)}"
    )

    print(
        f"Corrupted files: "
        f"{len(corrupted_files)}"
    )

    if invalid_shapes:

        print("\nInvalid shape examples:")

        for name, shape in invalid_shapes[:10]:

            print(
                f"  {name}: {shape}"
            )

    if corrupted_files:

        print("\nCorrupted file examples:")

        for name, error in corrupted_files[:10]:

            print(
                f"  {name}: {error}"
            )

    return (
        len(files) == expected_count
        and not invalid_shapes
        and not corrupted_files
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

print("=" * 60)
print("TRAIN FEATURE INTEGRITY CHECK")
print("=" * 60)

normal_ok = check_class(
    "normal"
)

anomaly_ok = check_class(
    "anomaly"
)


total_files = sum(
    len(
        list(
            (FEATURE_ROOT / label).glob("*.pt")
        )
    )
    for label in EXPECTED_COUNTS
)


print("\n" + "=" * 60)
print("FINAL RESULT")
print("=" * 60)

print(
    f"Total feature files: {total_files}"
)

if normal_ok and anomaly_ok:

    print(
        "\n✅ TRAIN FEATURE DATASET IS VALID"
    )

else:

    print(
        "\n❌ TRAIN FEATURE DATASET NEEDS ATTENTION"
    )