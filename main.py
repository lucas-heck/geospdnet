import logging
import os

# cuBLAS reads this when CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.alignment import RiemannianAlignment  # noqa: E402
from src.data import dataset_for, load_subject, splits  # noqa: E402
from src.results import write_results  # noqa: E402
from src.training import evaluate, train_model  # noqa: E402


def run_split(cfg, train, test, seed):
    """Fit alignment on training trials and score both test-time policies."""
    alignment = RiemannianAlignment().fit(train.x)
    x_train = alignment.transform(train.x)
    model, seconds = train_model(cfg, x_train, train.y, seed)
    online, fixed = evaluate(model, alignment, test, cfg)

    return dict(
        online=int((online == test.y).sum()),
        fixed=int((fixed == test.y).sum()),
        training_seconds=seconds,
    )


def experiments(cfg):
    dataset = cfg["dataset"]
    subjects = dataset_for(dataset).subject_list if cfg["subjects"] == "all" else cfg["subjects"]
    for subject in subjects:
        data = load_subject(dataset, subject, cfg["cache_path"])
        for seed in cfg["seeds"]:
            for session, fold, train, test in splits(data, cfg, seed):
                result = run_split(cfg, train, test, seed)
                n = len(test.y)
                logging.info(
                    "S%02d %s fold %s seed %s: online %.3f fixed %.3f",
                    subject,
                    session,
                    fold,
                    seed,
                    result["online"] / n,
                    result["fixed"] / n,
                )
                yield subject, session, fold, seed, n, result


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(config):
    cfg = OmegaConf.to_container(config, resolve=True)
    write_results(cfg, experiments(cfg))


if __name__ == "__main__":
    main()
