"""Environment smoke check: toy GATConv forward with edge features, one LightGBM fit, versions.

Run: ``uv run python -m amlgnn.smoke`` (or ``scripts/wp0_smoke.py``).
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from amlgnn.config import KEY_PACKAGES, installed_packages, resolve_device, set_seed


def toy_gat_forward(device: str = "cpu", seed: int = 0) -> torch.Tensor:
    """3-node directed toy graph, one GATConv layer with ``edge_dim``; returns node outputs."""
    from torch_geometric.nn import GATConv

    set_seed(seed)
    x = torch.randn(3, 4)
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]], dtype=torch.long)
    edge_attr = torch.randn(edge_index.size(1), 5)
    conv = GATConv(in_channels=4, out_channels=8, heads=2, edge_dim=5).to(device)
    with torch.no_grad():
        out = conv(x.to(device), edge_index.to(device), edge_attr=edge_attr.to(device))
    return out.cpu()


def toy_lightgbm_fit(seed: int = 0) -> float:
    """Fit LightGBM on a separable toy problem; returns training accuracy."""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    clf = lgb.LGBMClassifier(n_estimators=20, num_leaves=7, random_state=seed, verbose=-1)
    clf.fit(X, y)
    return float((clf.predict(X) == y).mean())


def versions() -> dict[str, str]:
    pkgs = installed_packages()
    out = {"python": sys.version.split()[0]}
    out.update({k: pkgs.get(k, "missing") for k in KEY_PACKAGES})
    return out


def main() -> None:
    for name, ver in versions().items():
        print(f"{name:24s} {ver}")
    cuda = torch.cuda.is_available()
    print(f"{'torch.cuda.is_available':24s} {cuda}")
    if cuda:
        print(f"{'cuda device':24s} {torch.cuda.get_device_name(0)}")
    for device in ["cpu"] + (["cuda"] if cuda else []):
        out = toy_gat_forward(device)
        print(f"GATConv forward [{device}]  output shape {tuple(out.shape)}")
    print(f"LightGBM toy fit         train acc {toy_lightgbm_fit():.3f}")
    print(f"device(auto) ->          {resolve_device('auto')}")


if __name__ == "__main__":
    main()
