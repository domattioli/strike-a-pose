# ruff: noqa: E501
"""Write the demo network for the browser: ``build/net.bin`` (float16, packed as text by pack_web.py) and ``web/net.json``.

Batch norm is folded into the convolutions. Usage: uv run python demo/export_web.py RUN_DIR/demo.pt
"""

import json
import sys
from pathlib import Path

import figure
import numpy as np
import torch
from torch import nn
from train_demo import Net, outline

OUT = Path(__file__).parent / "web"
BUILD = Path(__file__).parent / "build"


def fold(seq: nn.Sequential) -> list[tuple[torch.Tensor, torch.Tensor]]:
    mods, out = list(seq), []
    for i, m in enumerate(mods):
        if not isinstance(m, nn.Conv2d | nn.ConvTranspose2d):
            continue
        w, b = m.weight.detach().clone(), m.bias.detach().clone()
        bn = mods[i + 1] if i + 1 < len(mods) else None
        if isinstance(bn, nn.BatchNorm2d):
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w *= s.view(1, -1, 1, 1) if isinstance(m, nn.ConvTranspose2d) else s.view(-1, 1, 1, 1)
            b = bn.bias + s * (b - bn.running_mean)
        out.append((w.detach(), b.detach()))
    return out


def main(path: str) -> None:
    ck = torch.load(path, weights_only=True)
    net = Net()
    net.load_state_dict(ck["net"])
    net.eval()
    t: dict[str, torch.Tensor] = {}
    for i, (w, b) in enumerate(fold(net.enc)):
        t[f"e{i}w"], t[f"e{i}b"] = w, b
    for i, (w, b) in enumerate(fold(net.dec)):
        t[f"d{i}w"], t[f"d{i}b"] = w, b
    for k, m in (
        ("mu", net.mu),
        ("up", net.up),
        ("h0", net.head[0]),
        ("h1", net.head[2]),
        ("h2", net.head[4]),
    ):
        t[k + "w"], t[k + "b"] = m.weight.detach(), m.bias.detach()
    t["mean"], t["sd"] = ck["mean"], ck["sd"]
    BUILD.mkdir(exist_ok=True)
    im = figure.make(3, 5_000_000)[0]
    meta, off, buf = {}, 0, []
    for k, v in t.items():
        a = v.contiguous().numpy().astype(np.float16)
        assert np.isfinite(a).all(), k
        meta[k] = [list(a.shape), off]
        off += a.size
        buf.append(a.reshape(-1))
    np.concatenate(buf).tofile(BUILD / "net.bin")
    info = {
        "h": figure.H,
        "w": figure.W,
        "fit": [figure.FIT_H, figure.FIT_W],
        "joints": figure.JOINTS,
        "parts": figure.PARTS,
        "tensors": meta,
        "test": ck["test"],
        "steps": ck["step"],
    }
    (OUT / "net.json").write_text(json.dumps(info))
    # one worked example so the browser code can be checked against this file
    x = outline(im[:3], False)
    with torch.no_grad():
        m = net.encode(x)[0]
        ex = {
            "x": x.flatten(1).int().tolist(),
            "mu": m.tolist(),
            "img": net.decode(m).flatten(1).tolist(),
            "y": (net.head(m) * ck["sd"] + ck["mean"]).tolist(),
        }
    Path(path).with_name("example.json").write_text(json.dumps(ex))
    print("floats", off, "bytes", (BUILD / "net.bin").stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
