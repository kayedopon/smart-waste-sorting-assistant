import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


METADATA_PATH = Path("data/metadata.csv")

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

df = pd.read_csv(METADATA_PATH)

main_df = df[df["split"] != "stress"].copy()
stress_df = df[df["split"] == "stress"].copy()


# Training split
train_df, remaining_df = train_test_split(
    main_df,
    train_size=TRAIN_RATIO,
    stratify=main_df["class_label"],
    random_state=SEED,
)


# Validation and test splits
val_df, test_df = train_test_split(
    remaining_df,
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
    stratify=remaining_df["class_label"],
    random_state=SEED,
)

train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

df = pd.concat([
    train_df,
    val_df,
    test_df,
    stress_df,
], ignore_index=True)


df.to_csv(METADATA_PATH, index=False)

statistics = pd.crosstab(
    df["class_label"],
    df["split"],
    margins=True,
    margins_name="Total",
)

statistics = statistics[
    ["train", "validation", "test", "stress", "Total"]
]

print("\nDATASET DISTRIBUTION")
print("-" * 65)
print(statistics)

print("\nMetadata updated successfully.")