"""Config loading, run-directory creation and seeding.

A run config is a YAML file that may name a parent with ``extends: <path>``
(resolved relative to the child file). Parents are merged depth-first; child
values win, nested mappings merge key by key.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

VIEWS = ("SANITISED", "RAW")
DEVICES = ("auto", "cpu", "cuda")


@dataclass
class PathsConfig:
    data_root: str = "data"
    artifacts: str = "artifacts"
    results: str = "results/runs"


@dataclass
class Config:
    dataset: str = "transxion"
    view: str = "SANITISED"
    seed: int = 0
    device: str = "auto"
    wp: str = "wp0"
    model: str = "none"
    variant: str = "default"
    paths: PathsConfig = field(default_factory=PathsConfig)
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}, got {self.view!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    @property
    def run_id(self) -> str:
        return f"{self.wp}_{self.model}_{self.view.lower()}_{self.variant}_s{self.seed}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- loading


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``override`` merged into ``base``; nested dicts merge recursively."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml_with_extends(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"cyclic 'extends' at {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    parent_dict = load_yaml_with_extends(path.parent / parent, _seen | {path})
    return deep_merge(parent_dict, raw)


def config_from_dict(d: dict[str, Any]) -> Config:
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)} (put model settings under 'params')")
    d = dict(d)
    paths = d.pop("paths", {}) or {}
    path_known = {f.name for f in dataclasses.fields(PathsConfig)}
    if set(paths) - path_known:
        raise ValueError(f"unknown paths keys: {sorted(set(paths) - path_known)}")
    return Config(paths=PathsConfig(**paths), **d)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    d = load_yaml_with_extends(path)
    if overrides:
        d = deep_merge(d, overrides)
    return config_from_dict(d)


# --------------------------------------------------------------------------- seeding / device


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return device


# --------------------------------------------------------------------------- provenance


def git_commit(repo: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        )
        commit = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def installed_packages() -> dict[str, str]:
    """``pip freeze`` equivalent from the running interpreter's metadata (works without pip)."""
    pkgs: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            pkgs[name.lower()] = dist.version
    return dict(sorted(pkgs.items()))


def freeze_hash(pkgs: dict[str, str]) -> str:
    text = "\n".join(f"{k}=={v}" for k, v in pkgs.items())
    return hashlib.sha256(text.encode()).hexdigest()[:16]


KEY_PACKAGES = (
    "torch", "torch-geometric", "numpy", "pandas", "pyarrow", "scikit-learn",
    "xgboost", "lightgbm", "shap", "networkx", "transformers", "sentence-transformers",
)


# --------------------------------------------------------------------------- run dirs


@dataclass
class RunDir:
    path: Path
    skip: bool  # True when metrics.json already exists and force is False


def make_run_dir(cfg: Config, force: bool = False, root: Path = REPO_ROOT) -> RunDir:
    """Create ``<results>/<run_id>/`` and write config.yaml and run_meta.json.

    If the run already has ``metrics.json`` and ``force`` is False, nothing is
    written and ``skip`` is True.
    """
    path = (root / cfg.paths.results / cfg.run_id).resolve()
    if (path / "metrics.json").exists() and not force:
        return RunDir(path=path, skip=True)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    pkgs = installed_packages()
    meta = {
        "run_id": cfg.run_id,
        "seed": cfg.seed,
        "git_commit": git_commit(root),
        "pip_freeze_hash": freeze_hash(pkgs),
        "python": sys.version.split()[0],
        "packages": {k: pkgs[k] for k in KEY_PACKAGES if k in pkgs},
        "start_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    with (path / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return RunDir(path=path, skip=False)
