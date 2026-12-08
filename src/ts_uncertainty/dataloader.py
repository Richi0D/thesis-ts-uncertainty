"""Fixed train / val / test datasets of Samples, generated once and reused by every training run.

1. once:     datasets = create_datasets(train_df, val_df, test_df, T, H, ...)
             save_datasets(datasets, "data/datasets/T512_H64")
2. each run: datasets = load_datasets("data/datasets/T512_H64")
             train_loader, val_loader = make_dataloaders(datasets, batch_size=64, covariates=("shift",))
             test_samples = datasets["test"]          # list[Sample] for the metrics

Splits:
    train  mix of SyntheticGenerator, ChaoticGenerator and RealSampler(train_df), source drawn by
           weight, each sample perturbed by a random Injector with probability inject_prob
    val    RealSampler(val_df), optionally perturbed by val_injector
    test   RealSampler(test_df), optionally perturbed by test_injector

The datasets are stored as Samples (one pickle per split + settings.json), so which covariates
a model gets is still chosen per run in make_dataloaders. Batches are dicts in the layout of
``TiRex2Model.forward``:

    context            (B, 1, T)      target history (Vt = 1, the samples are univariate)
    target             (B, 1, H)      ground truth
    future_covariates  (B, C, T + H)  the covariates named in ``covariates`` (key absent if none)
    shift_mask         (B, T + H)     True while a shift episode is active
    season_length      (B,)
    source             list[str]      data source of each sample

Covariates: a batch needs the same covariates in every sample, so they are selected by name.
Samples without one of the indicator covariates (ZERO_FILL_COVARIATES, e.g. clean samples) get
zeros there, which is exactly "no shift" / "no spike". Other covariates must be in every sample.
"""

import copy
import dataclasses
import json
import pickle
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ts_uncertainty.injection import Injector
from ts_uncertainty.real import RealSampler
from ts_uncertainty.sample import Sample
from ts_uncertainty.synthetic import SyntheticGenerator

SPLITS = ("train", "val", "test")
ZERO_FILL_COVARIATES = ("shift", "shift_ramp", "shift_effect", "spike")  # 0 = no shift / no spike


# --- creating the samples (once) ---------------------------------------------------------


def create_datasets(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    context_length: int,
    horizon: int,
    n_train: int = 50_000,
    n_val: int = 2_000,
    n_test: int = 2_000,
    weights: Mapping[str, float] | None = None,
    injectors: Injector | Sequence[Injector] | None = None,
    inject_prob: float = 0.5,
    val_injector: Injector | None = None,
    test_injector: Injector | None = None,
    seed: int = 0,
) -> dict[str, list[Sample]]:
    """Draw the train / val / test Samples (see module docstring); deterministic given seed.

    weights: per train source "synthetic" / "chaotic" / "real" (default 1 / 1 / 2); a source with
        weight 0 is not built. ChaoticGenerator takes ~0.1 s per sample, so n_train=50_000 with
        the default weights takes ~20 min once.
    injectors: Injectors to choose from (uniformly) for perturbed train samples; default one
        Injector with noise, spikes and shifts.
    """
    T, H = context_length, horizon
    weights = {"synthetic": 1.0, "chaotic": 1.0, "real": 2.0} if weights is None else dict(weights)
    if unknown := set(weights) - {"synthetic", "chaotic", "real"}:
        raise ValueError(f"unknown sources {unknown}; choose from synthetic, chaotic, real")
    if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    if not 0 <= inject_prob <= 1:
        raise ValueError("inject_prob must be in [0, 1]")
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(6)]
    if injectors is None:
        injectors = [Injector(noise=True, spikes=True, shift=True)]
    elif isinstance(injectors, Injector):
        injectors = [injectors]
    # Copies reseeded from `seed`, so the result doesn't depend on the injectors' current state.
    inj_seeds = np.random.SeedSequence(seeds[0]).spawn(len(injectors) + 2)
    injectors = [_reseeded(inj, s) for inj, s in zip(injectors, inj_seeds)]
    val_injector = _reseeded(val_injector, inj_seeds[-2])
    test_injector = _reseeded(test_injector, inj_seeds[-1])

    sources: dict[str, Iterator[Sample]] = {}
    if weights.get("synthetic", 0) > 0:
        sources["synthetic"] = SyntheticGenerator(T, H, seed=seeds[1])
    if weights.get("chaotic", 0) > 0:
        from ts_uncertainty.chaotic import ChaoticGenerator  # pulls in dysts

        sources["chaotic"] = ChaoticGenerator(T, H, seed=seeds[2])
    if weights.get("real", 0) > 0:
        sources["real"] = RealSampler(train_df, T, H, seed=seeds[3], normalize="none")

    names = list(sources)
    probs = np.array([weights[n] for n in names]) / sum(weights[n] for n in names)
    rng = np.random.default_rng(seeds[4])
    train = []
    for _ in tqdm(range(n_train), desc="train samples"):
        name = names[int(rng.choice(len(names), p=probs))]
        s = _with_source(next(sources[name]), name)
        if injectors and rng.random() < inject_prob:
            s = injectors[int(rng.integers(len(injectors)))](s)
        train.append(s)

    val_seed, test_seed = np.random.SeedSequence(seeds[5]).generate_state(2)
    return {
        "train": train,
        "val": _draw_real(RealSampler(val_df, T, H, seed=int(val_seed), normalize="none"), n_val, val_injector),
        "test": _draw_real(RealSampler(test_df, T, H, seed=int(test_seed), normalize="none"), n_test, test_injector),
    }


def _reseeded(injector: Injector | None, seed: np.random.SeedSequence) -> Injector | None:
    if injector is None:
        return None
    injector = copy.deepcopy(injector)
    injector.rng = np.random.default_rng(seed)
    return injector


def _with_source(s: Sample, source: str) -> Sample:
    return dataclasses.replace(s, info={**s.info, "source": source})


def _draw_real(sampler: RealSampler, n: int, injector: Injector | None) -> list[Sample]:
    samples = [_with_source(next(sampler), "real") for _ in range(n)]
    return [injector(s) for s in samples] if injector is not None else samples


def save_datasets(datasets: Mapping[str, list[Sample]], path: str | Path, **settings) -> None:
    """One pickle per split plus settings.json (sizes, T, H and any extra `settings` you pass,
    e.g. the arguments of create_datasets, to document how the data was made)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for split, samples in datasets.items():
        with open(path / f"{split}.pkl", "wb") as f:
            pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    first = next(iter(datasets.values()))[0]
    meta = {
        "context_length": len(first.context),
        "horizon": len(first.target),
        "sizes": {split: len(samples) for split, samples in datasets.items()},
        **settings,
    }
    (path / "settings.json").write_text(json.dumps(meta, indent=2, default=str))


def load_datasets(path: str | Path, splits: Sequence[str] = SPLITS) -> dict[str, list[Sample]]:
    """Read the splits written by save_datasets."""
    path = Path(path)
    out = {}
    for split in splits:
        with open(path / f"{split}.pkl", "rb") as f:
            out[split] = pickle.load(f)
    return out


# --- Samples -> tensors -------------------------------------------------------------------


def to_tensors(samples: Sequence[Sample], covariates: Sequence[str] = ()) -> dict:
    """Stack Samples of equal T and H into the batch dict described in the module docstring."""
    if not samples:
        raise ValueError("no samples")
    T, H = len(samples[0].context), len(samples[0].target)
    if any(len(s.context) != T or len(s.target) != H for s in samples):
        raise ValueError("all samples need the same context length and horizon")
    batch = {
        "context": torch.from_numpy(np.stack([s.context for s in samples]).astype(np.float32))[:, None],
        "target": torch.from_numpy(np.stack([s.target for s in samples]).astype(np.float32))[:, None],
        "shift_mask": torch.from_numpy(np.stack([s.shift_mask for s in samples])),
        "season_length": torch.tensor([s.season_length for s in samples]),
        "source": [s.info.get("source", "") for s in samples],
    }
    if covariates:
        batch["future_covariates"] = torch.from_numpy(np.stack([_select_covariates(s, covariates) for s in samples]))
    return batch


def iter_batches(samples: Sequence[Sample], batch_size: int = 64, covariates: Sequence[str] = ()):
    """Yield (indices, batch) with to_tensors batches of at most batch_size Samples.

    Samples may differ in T and H: they are grouped by (T, H) (groups in order of first
    appearance, original order inside a group), so every batch has one length; `indices` are
    the positions of the batch's samples in `samples`, to put the outputs back in order.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    groups: dict[tuple[int, int], list[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault((len(s.context), len(s.target)), []).append(i)
    for idx in groups.values():
        for j in range(0, len(idx), batch_size):
            chunk = idx[j : j + batch_size]
            yield chunk, to_tensors([samples[i] for i in chunk], covariates)


def _select_covariates(s: Sample, names: Sequence[str]) -> np.ndarray:
    """(C, T + H) float32 with the covariates `names` of s, zeros for missing indicator covariates."""
    out = np.zeros((len(names), len(s.context) + len(s.target)), dtype=np.float32)
    for i, name in enumerate(names):
        if name in s.covariate_names:
            out[i] = s.covariate[:, s.covariate_names.index(name)]
        elif name not in ZERO_FILL_COVARIATES:
            raise ValueError(
                f"sample from {s.info.get('source', '?')!r} has no covariate {name!r} "
                f"(has {s.covariate_names}); only {ZERO_FILL_COVARIATES} can be zero-filled"
            )
    return out


# --- datasets / dataloaders (each run) -----------------------------------------------------


class SampleDataset(Dataset):
    """Map-style dataset over fixed Samples, converted to stacked tensors once (fast indexing,
    no per-object copies in worker processes). Items are dicts; the default collate stacks them."""

    def __init__(self, samples: Sequence[Sample], covariates: Sequence[str] = ()):
        self.tensors = to_tensors(samples, covariates)
        self.n = len(samples)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        return {k: v[i] for k, v in self.tensors.items()}


def make_dataloaders(
    datasets: Mapping[str, Sequence[Sample]],
    batch_size: int = 64,
    covariates: Sequence[str] = (),
    num_workers: int = 0,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Train (shuffled, reproducible order via seed) and val DataLoaders from fixed Samples."""
    train = SampleDataset(datasets["train"], covariates)
    val = SampleDataset(datasets["val"], covariates)
    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader
