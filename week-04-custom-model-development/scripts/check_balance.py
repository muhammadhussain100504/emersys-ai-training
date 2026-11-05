from pathlib import Path
import pandas as pd

manifest_path = Path("manifests/dataset_inspection.csv")

if not manifest_path.exists():
    raise FileNotFoundError(
        "Pehle prepare_dataset.py run karo."
    )

df = pd.read_csv(manifest_path)

# Invalid files manifest mein nahi hain.
# Exact duplicate copies ko count se exclude karo.
df = df[df["is_duplicate"] == False]

counts = df["class_name"].value_counts()
percentages = df["class_name"].value_counts(normalize=True) * 100

print("Class distribution:\n")

for class_name in ["free", "busy"]:
    count = int(counts.get(class_name, 0))
    percentage = float(percentages.get(class_name, 0))

    print(
        f"{class_name}: {count} images "
        f"({percentage:.2f}%)"
    )

if len(counts) == 2:
    majority = int(counts.max())
    minority = int(counts.min())

    print(f"\nMajority/minority ratio: {majority / minority:.2f}:1")
else:
    print("\nWarning: Ek ya zyada classes missing hain.")
