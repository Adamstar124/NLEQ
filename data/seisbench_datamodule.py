import copy
import itertools
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset


@dataclass
class SeisBenchConfig:
    dataset: str
    split: str
    batch_size: int
    num_workers: int
    shuffle: bool
    window_length: int
    channels: int
    phases: Tuple[str, ...]
    limit_samples: int
    labeller: Dict[str, Any]


class _LimitedIterable(IterableDataset):
    def __init__(self, dataset: Iterable, limit: int):
        super().__init__()
        self.dataset = dataset
        self.limit = limit

    def __iter__(self):
        for idx, item in enumerate(self.dataset):
            if idx >= self.limit:
                break
            yield item


def _extract_xy(sample: Any) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(sample, dict):
        if "X" in sample:
            x = sample["X"]
        else:
            x = sample.get("waveform")
        if "y" in sample:
            y = sample["y"]
        else:
            y = sample.get("labels") or sample.get("target")
        if x is None or y is None:
            raise ValueError("Sample dict missing waveform/target keys")
        return x, y

    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        return sample[0], sample[1]

    raise ValueError("Unsupported sample type from SeisBench generator")


def _normalize_waveform(x: np.ndarray, channels: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        if x.shape[0] != channels and x.shape[1] == channels:
            x = x.T
    return x


def _normalize_targets(y: np.ndarray) -> np.ndarray:
    # Target format: framewise binary labels with two channels [P, S].
    # Final shape is [2, T] float32 (later batched to [B, 2, T]).
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        raise ValueError("Targets must be framewise labels for P/S; got 1D")
    if y.ndim == 2:
        if y.shape[0] != 2 and y.shape[1] == 2:
            y = y.T
    return y


def _collate(batch: Iterable[Any], channels: int) -> Dict[str, torch.Tensor]:
    xs = []
    ys = []
    for sample in batch:
        x, y = _extract_xy(sample)
        x = _normalize_waveform(x, channels)
        y = _normalize_targets(y)
        xs.append(torch.from_numpy(x))
        ys.append(torch.from_numpy(y))

    waveform = torch.stack(xs, dim=0)
    targets = torch.stack(ys, dim=0)
    return {"waveform": waveform, "targets": targets}


def _build_labeller(sbg, cfg: SeisBenchConfig):
    pick_columns = {
        "trace_p_arrival_sample": "P",
        "trace_s_arrival_sample": "S",
    }
    labeller_cfg = cfg.labeller or {}
    name = str(labeller_cfg.get("name", "ProbabilisticLabeller"))
    kwargs = dict(labeller_cfg.get("kwargs", {}))
    if name == "ProbabilisticLabeller":
        kwargs.setdefault("noise_column", False)
    kwargs.setdefault("label_columns", pick_columns)
    kwargs.setdefault("key", ("X", "y"))

    labeller_cls = getattr(sbg, name, None)
    if labeller_cls is None:
        raise ValueError(f"Unknown labeller '{name}' in config")
    return labeller_cls(**kwargs)


class _SinglePickSelector:
    def __init__(self, pick_columns, selection="earliest", key="X"):
        self.pick_columns = list(pick_columns)
        self.selection = selection
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        if self.selection not in ("random", "first", "earliest"):
            raise ValueError("selection must be 'random', 'first', or 'earliest'")

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]
        metadata = copy.deepcopy(metadata)

        valid = []
        for col in self.pick_columns:
            if col not in metadata:
                continue
            value = np.asarray(metadata[col], dtype=float)
            if value.size == 0:
                continue
            if np.isnan(value).all():
                continue
            valid.append((col, value))

        if not valid:
            state_dict[self.key[1]] = (x, metadata)
            return

        if self.selection == "first":
            chosen = valid[0][0]
        elif self.selection == "random":
            chosen = random.choice(valid)[0]
        else:
            chosen = min(valid, key=lambda item: np.nanmin(item[1]))[0]

        for col in self.pick_columns:
            if col == chosen or col not in metadata:
                continue
            value = np.asarray(metadata[col], dtype=float)
            metadata[col] = np.full_like(value, np.nan, dtype=float)

        state_dict[self.key[1]] = (x, metadata)


def _build_generator(sbg, dataset, cfg: SeisBenchConfig):
    generator = sbg.GenericGenerator(dataset)

    pick_columns = {
        "trace_p_arrival_sample": "P",
        "trace_s_arrival_sample": "S",
    }
    window = sbg.WindowAroundSample(
        list(pick_columns.keys()),
        samples_before=cfg.window_length // 2,
        windowlen=cfg.window_length,
        strategy="pad",
        axis=-1,
        key="X",
    )
    normalize = sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type="std")
    labeller = _build_labeller(sbg, cfg)
    augmentations = [window, normalize]
    single_pick = bool((cfg.labeller or {}).get("single_pick", False))
    if single_pick and getattr(labeller, "label_type", None) == "multi_class":
        augmentations.append(_SinglePickSelector(pick_columns.keys()))
    augmentations.append(labeller)

    generator.add_augmentations(augmentations)
    return generator


def _select_split(dataset, split: str):
    if hasattr(dataset, "train_dev_test"):
        train, dev, test = dataset.train_dev_test()
    elif hasattr(dataset, "train_validation_test"):
        train, dev, test = dataset.train_validation_test()
    else:
        return dataset

    split = split.lower()
    if split in ("train", "tr"):
        return train
    if split in ("dev", "val", "valid", "validation"):
        return dev
    if split in ("test", "te"):
        return test
    return train


def build_dataloader(cfg: SeisBenchConfig) -> DataLoader:
    try:
        import seisbench.data as sbd
        import seisbench.generate as sbg
    except ImportError as exc:
        raise ImportError("SeisBench is not installed. Please install it.") from exc

    dataset_cls = getattr(sbd, cfg.dataset)
    try:
        dataset = dataset_cls(download=False)
    except TypeError:
        dataset = dataset_cls()

    dataset = _select_split(dataset, cfg.split)
    generator = _build_generator(sbg, dataset, cfg)

    if cfg.limit_samples and hasattr(generator, "__len__"):
        limit = min(cfg.limit_samples, len(generator))
        generator = Subset(generator, list(range(limit)))
    elif cfg.limit_samples:
        generator = _LimitedIterable(generator, cfg.limit_samples)

    return DataLoader(
        generator,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle,
        num_workers=cfg.num_workers,
        collate_fn=lambda batch: _collate(batch, cfg.channels),
        drop_last=True,
    )
