import torch

from amlgnn.smoke import toy_gat_forward, toy_lightgbm_fit, versions


def test_gatconv_edge_dim_forward_cpu():
    out = toy_gat_forward("cpu")
    assert out.shape == (3, 16)  # 2 heads x 8 channels, concatenated
    assert torch.isfinite(out).all()


def test_gatconv_deterministic_under_seed():
    assert torch.equal(toy_gat_forward("cpu", seed=1), toy_gat_forward("cpu", seed=1))


def test_lightgbm_fit():
    assert toy_lightgbm_fit() > 0.9


def test_versions_present():
    v = versions()
    for pkg in ("torch", "torch-geometric", "lightgbm"):
        assert v[pkg] != "missing"


def test_pyg_has_no_compiled_extensions():
    # Do not depend on pyg-lib, torch-scatter or torch-sparse.
    from amlgnn.config import installed_packages

    pkgs = installed_packages()
    for name in ("pyg-lib", "torch-scatter", "torch-sparse"):
        assert name not in pkgs
