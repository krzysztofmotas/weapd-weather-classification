import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import DATA, ROOT, SPLIT, load_split
from experiment_log import log_run, score

BINS = 16
SEED = 42


def color_histogram(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
    image.thumbnail((128, 128))
    hsv = np.asarray(image.convert("HSV")).reshape(-1, 3)
    channels = [np.histogram(hsv[:, c], bins=BINS, range=(0, 256))[0] for c in range(3)]
    return np.concatenate(channels) / len(hsv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()

    table, _ = load_split(args.split)
    with ThreadPoolExecutor(6) as pool:
        features = np.stack(list(pool.map(lambda p: color_histogram(args.data / p), table["path"])))
    labels = table["label"].to_numpy()
    train = (table["split"] == "train").to_numpy()
    val = (table["split"] == "val").to_numpy()

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "hsv_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }
    for name, model in models.items():
        model.fit(features[train], labels[train])
        metrics = score(labels[val], model.predict(features[val]))
        print(f"{name}: macro-F1 {metrics['macro_f1']:.4f}, accuracy {metrics['accuracy']:.4f}")
        log_run(
            args.output, run_id=f"baseline_{name}", status="ok", model=name, strategy="baseline",
            seed=SEED, val_macro_f1=metrics["macro_f1"], val_accuracy=metrics["accuracy"],
        )


if __name__ == "__main__":
    main()
