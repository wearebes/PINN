"""Write the latest experiment's timing and validation results."""

import csv
import json
from pathlib import Path
import sys


FIELDS = (
    "resolution", "generation_seconds", "training_seconds", "best_epoch",
    "epochs_run", "best_val_mse", "final_val_mse",
)


def write_summary(run_dir: Path, resolutions: list[str]) -> Path:
    rows = {n: {"resolution": n} for n in resolutions}
    duration_fields = {"generate": "generation_seconds", "train": "training_seconds"}
    with (run_dir / "timing.tsv").open(encoding="utf-8", newline="") as timing:
        for event in csv.DictReader(timing, delimiter="\t"):
            if event["status"] != "started":
                rows[event["resolution"]][duration_fields[event["stage"]]] = event["elapsed_seconds"]

    for n, row in rows.items():
        phase_log = run_dir / "logs" / f"train_N{n}_phases.jsonl"
        if not phase_log.is_file():
            continue
        with phase_log.open(encoding="utf-8") as phases:
            for line in phases:
                event = json.loads(line)
                if event["event"] != "training_end":
                    continue
                if event["best_epoch"] >= 0:
                    row["best_epoch"] = event["best_epoch"]
                row["epochs_run"] = event.get("epochs_run")
                if event.get("loss_fn") == "mse":
                    row["best_val_mse"] = event["best_val_loss"]
                    row["final_val_mse"] = event["final_val_loss"]
                break

    summary_path = run_dir.parent.parent / "summary.csv"
    temporary_path = run_dir / "summary.csv.tmp"
    with temporary_path.open("w", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    temporary_path.replace(summary_path)
    return summary_path


if __name__ == "__main__":
    run, *resolutions = sys.argv[1:]
    print(f"Experiment summary: {write_summary(Path(run), resolutions)}")
