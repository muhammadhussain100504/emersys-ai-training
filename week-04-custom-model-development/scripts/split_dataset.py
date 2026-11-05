from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

manifest_path = Path("manifests/dataset_inspection.csv")
output_dir = Path("manifests")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(manifest_path)

# Exact duplicates ko split se pehle exclude karo
df = df[df["is_duplicate"] == False].copy()

# Dono classes ka data hona zaroori hai
if set(df["class_name"].unique()) != {"free", "busy"}:
    raise ValueError(
        "Dataset mein free aur busy dono classes honi chahiye."
    )

# Same camera + same parking slot ko group banao
def get_group_id(image_path):
    path = Path(image_path)

    # Camera folder: jaise A ya B
    camera = path.parts[-3]

    # Filename ka last part slot ID hota hai
    # Example: 20150703_1425_32.jpg -> 32
    slot_id = path.stem.rsplit("_", 1)[-1]

    return f"{camera}_{slot_id}"

df["group_id"] = df["image_path"].apply(get_group_id)

# Pehle 15% groups ko test set mein rakho
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

trainval_idx, test_idx = next(
    split1.split(df, groups=df["group_id"])
)

trainval = df.iloc[trainval_idx].copy()
test = df.iloc[test_idx].copy()

# Remaining 85% mein se validation ke liye 15% total
val_fraction = 0.15 / 0.85

split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=val_fraction,
    random_state=42
)

train_idx, val_idx = next(
    split2.split(trainval, groups=trainval["group_id"])
)

train = trainval.iloc[train_idx].copy()
val = trainval.iloc[val_idx].copy()

# Verify no parking-slot group crosses split boundaries
assert set(train.group_id).isdisjoint(val.group_id)
assert set(train.group_id).isdisjoint(test.group_id)
assert set(val.group_id).isdisjoint(test.group_id)

# Save split manifests
for split_name, split_df in [
    ("train", train),
    ("validation", val),
    ("test", test),
]:
    split_df.drop(columns=["is_duplicate"]).to_csv(
        output_dir / f"{split_name}.csv",
        index=False
    )

    print(f"\n{split_name.upper()}: {len(split_df)} images")
    print(split_df["class_name"].value_counts())

print("\nSplits saved in manifests/")
