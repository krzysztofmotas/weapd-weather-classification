import csv
from datetime import date

from sklearn.metrics import accuracy_score, f1_score

COLUMNS = [
    "run_id", "date", "status", "model", "strategy", "seed", "epochs",
    "batch_size", "lr", "val_macro_f1", "val_accuracy", "notes",
]


def score(targets, predictions):
    return {
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "accuracy": accuracy_score(targets, predictions),
    }


def log_run(output, **values):
    path = output / "experiments" / "log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    row = {"date": date.today().isoformat(), **values}
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow({
            key: f"{value:.4f}" if key.startswith("val_") and value != "" else value
            for key, value in row.items()
        })
