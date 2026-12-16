import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from braindecode.datasets import BaseConcatDataset, MOABBDataset
from braindecode.preprocessing import (
    Filter,
    Pick,
    Preprocessor,
    Resample,
    create_windows_from_events,
    preprocess,
)
from moabb import datasets
from sklearn.model_selection import StratifiedKFold


@dataclass
class Trials:
    """EEG in microvolts (trial, channel, sample), with one label and session per trial."""

    x: np.ndarray
    y: np.ndarray
    sessions: np.ndarray

    def __getitem__(self, ids):
        return Trials(self.x[ids], self.y[ids], self.sessions[ids])


def dataset_for(config):
    return getattr(datasets, config["moabb_class"])(**config["moabb_kwargs"])


def load_subject(config, subject, cache_dir):
    """Cache preprocessed trials before fitting any alignment."""
    signature = hashlib.sha256(
        json.dumps(["geo-v1", config], sort_keys=True).encode()
    ).hexdigest()[:16]
    path = Path(cache_dir).expanduser() / config["dataset_name"] / signature / f"S{subject:02d}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **load_trials(config, subject))
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as arrays:
        return Trials(arrays["filtered"], arrays["labels"], arrays["sessions"])


def load_trials(config, subject):
    dataset = dataset_for(config)
    recordings = MOABBDataset(dataset_name=dataset, subject_ids=[subject])
    recordings = BaseConcatDataset(
        [r for r in recordings.datasets if str(r.description["session"]) in config["sessions"]]
    )
    native, rate = config["native_sfreq"], config["sfreq"]
    if any(run.raw.info["sfreq"] != native for run in recordings.datasets):
        raise ValueError("Unexpected native sampling frequency")
    steps = [Pick(picks=config["channels"]), Preprocessor(to_microvolts)]
    if native != rate:
        steps.append(Resample(sfreq=rate, n_jobs=1, verbose=False))
    steps.append(
        Filter(l_freq=config["fmin"], h_freq=config["fmax"], phase="zero", n_jobs=1, verbose=False)
    )
    preprocess(recordings, steps, n_jobs=1)
    # Braindecode already shifts annotations by dataset.interval[0], so offsets start there.
    windows = create_windows_from_events(
        recordings,
        trial_start_offset_samples=round(config["tmin"] * rate),
        trial_stop_offset_samples=round(
            (config["tmax"] - (dataset.interval[1] - dataset.interval[0])) * rate
        ),
        window_size_samples=None,
        window_stride_samples=None,
        mapping={name: i for i, name in enumerate(config["events"])},
        preload=True,
        use_mne_epochs=False,
        n_jobs=1,
    )
    # Axes: trials, configured channels, time samples in microvolts.
    filtered = np.stack([trial for trial, _, _ in windows]).astype(np.float32)
    if filtered.shape[1:] != (len(config["channels"]), config["n_times"]):
        raise ValueError("Incomplete trials or mismatched n_times")
    metadata = windows.get_metadata()
    return dict(
        filtered=filtered,
        labels=metadata["target"].to_numpy(dtype=np.int64),
        sessions=np.asarray(metadata["session"], dtype=str),
    )


def to_microvolts(data):
    return data * 1e6


def splits(data, cfg, seed):
    """Yield session name, fold number, training trials and held-out trials."""
    dataset = cfg["dataset"]
    if cfg["evaluation"]["name"] == "cross_session":
        source, target = dataset["train_sessions"], dataset["test_sessions"]
        if not target:
            raise ValueError(f"{dataset['dataset_name']} has no cross-session split")
        train = np.isin(data.sessions, source)
        test = np.isin(data.sessions, target)
        name = f"{'+'.join(source)}_to_{'+'.join(target)}"
        yield name, 0, data[train], data[test]
        return

    for session in dataset["sessions"]:
        trials = data[data.sessions == session]
        cv = StratifiedKFold(cfg["evaluation"]["n_folds"], shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(cv.split(trials.x, trials.y)):
            yield session, fold, trials[np.sort(train)], trials[np.sort(test)]
