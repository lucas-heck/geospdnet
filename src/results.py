import csv
import logging
from itertools import chain
from pathlib import Path


def write_results(cfg, fits):
    """Replace the experiment CSV and flush each completed fit."""
    directory = Path(cfg["output_dir"]).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    dataset, evaluation, model = (
        cfg["dataset"]["dataset_name"],
        cfg["evaluation"]["name"],
        cfg["model_name"],
    )
    suffix = f"_{cfg['condition']}" if cfg["condition"] else ""
    path = directory / f"{dataset}_{evaluation}_{model}{suffix}.csv"
    fits = iter(fits)
    first = next(fits, None)
    if first is None:
        raise ValueError("No fits matched the experiment selection")
    logging.info("Writing results to %s", path.resolve())
    with path.open("w", newline="") as stream:
        writer = None
        for subject, session, fold, seed, trials, result in chain([first], fits):
            for alignment in ("online", "fixed"):
                correct = result[alignment]
                row = dict(
                    dataset=dataset,
                    evaluation=evaluation,
                    model=model,
                    alignment=alignment,
                    subject=subject,
                    session=session,
                    fold=fold,
                    seed=seed,
                    trials=trials,
                    correct=correct,
                    accuracy=correct / trials,
                    condition=cfg["condition"],
                    K=cfg["model"].get("k"),
                    training_seconds=result["training_seconds"],
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
    return path
