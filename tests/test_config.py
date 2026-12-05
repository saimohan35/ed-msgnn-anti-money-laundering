import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from amlgnn.config import (
    Config,
    PathsConfig,
    deep_merge,
    load_config,
    make_run_dir,
    resolve_device,
    set_seed,
)

REPO = Path(__file__).resolve().parents[1]


def test_base_config_loads():
    cfg = load_config(REPO / "configs" / "base.yaml")
    assert cfg.view == "SANITISED"
    assert cfg.device == "auto"
    assert cfg.seed == 0


def test_extends_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "dataset: transxion\nseed: 0\nparams: {lr: 0.001, depth: 2}\npaths: {results: r}\n"
    )
    (tmp_path / "run.yaml").write_text(
        "extends: base.yaml\nwp: wp5\nmodel: lgbm\nparams: {depth: 4}\n"
    )
    cfg = load_config(tmp_path / "run.yaml", overrides={"seed": 3})
    assert cfg.params == {"lr": 0.001, "depth": 4}
    assert cfg.seed == 3
    assert cfg.paths.results == "r"
    assert cfg.run_id == "wp5_lgbm_sanitised_default_s3"


def test_cyclic_extends_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="cyclic"):
        load_config(tmp_path / "a.yaml")


def test_unknown_key_and_bad_values_rejected(tmp_path):
    (tmp_path / "c.yaml").write_text("lr: 0.1\n")
    with pytest.raises(ValueError, match="unknown"):
        load_config(tmp_path / "c.yaml")
    with pytest.raises(ValueError):
        Config(view="raw")
    with pytest.raises(ValueError):
        Config(device="gpu")


def test_deep_merge_does_not_mutate():
    a = {"x": {"y": 1}}
    out = deep_merge(a, {"x": {"z": 2}})
    assert out == {"x": {"y": 1, "z": 2}}
    assert a == {"x": {"y": 1}}


def test_set_seed_reproducible():
    set_seed(7)
    a = (np.random.rand(3), torch.rand(3))
    set_seed(7)
    b = (np.random.rand(3), torch.rand(3))
    assert np.array_equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_resolve_device():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cpu", "cuda")


def test_make_run_dir_writes_and_skips(tmp_path):
    cfg = Config(wp="wp0", model="smoke", paths=PathsConfig(results="runs"))
    rd = make_run_dir(cfg, root=tmp_path)
    assert not rd.skip
    assert rd.path == (tmp_path / "runs" / "wp0_smoke_sanitised_default_s0").resolve()
    saved = yaml.safe_load((rd.path / "config.yaml").read_text())
    assert saved["model"] == "smoke" and saved["seed"] == 0
    meta = json.loads((rd.path / "run_meta.json").read_text())
    assert {"git_commit", "pip_freeze_hash", "start_time", "seed", "packages"} <= set(meta)
    assert "torch" in meta["packages"]

    (rd.path / "metrics.json").write_text("{}")
    assert make_run_dir(cfg, root=tmp_path).skip
    assert not make_run_dir(cfg, force=True, root=tmp_path).skip
