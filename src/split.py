from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dataset_index import build_index, find_similar_pairs, group_similar

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "weapd"
OUTPUT = ROOT / "splits" / "split.csv"

SEED = 42
SIMILARITY_THRESHOLD = 25
FOLDS = 20
TEST_FOLDS = 3
VAL_FOLDS = 3


def drop_identical_files(index):
    labels_per_file = index.groupby("sha256")["label"].transform("nunique")
    consistent = index[labels_per_file == 1]
    return consistent.drop_duplicates("sha256").reset_index(drop=True)


def assign_splits(index):
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = pd.Series("train", index=index.index)
    for fold, (_, members) in enumerate(folds.split(index, index["label"], index["group"])):
        if fold < TEST_FOLDS:
            splits.iloc[members] = "test"
        elif fold < TEST_FOLDS + VAL_FOLDS:
            splits.iloc[members] = "val"
    return splits


def main():
    index = build_index(DATA)
    unique = drop_identical_files(index)
    pairs = find_similar_pairs(unique, SIMILARITY_THRESHOLD)
    unique["group"] = group_similar(len(unique), pairs)
    unique["split"] = assign_splits(unique)

    if unique.groupby("group")["split"].nunique().max() != 1:
        raise RuntimeError("Podobne zdjęcia trafiły do różnych części podziału")

    OUTPUT.parent.mkdir(exist_ok=True)
    unique[["path", "label", "group", "split"]].to_csv(OUTPUT, index=False, lineterminator="\n")

    table = pd.crosstab(unique["label"], unique["split"], margins=True)[["train", "val", "test", "All"]]
    print(f"Usunięto {len(index) - len(unique)} z {len(index)} plików")
    print(table)


if __name__ == "__main__":
    main()
