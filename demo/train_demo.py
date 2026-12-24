# ruff: noqa: E501
"""Train the browser demo's network: outline in, 128 numbers, shaded figure and joints out.

A prototype beside the research models. It shares their design (convolutional VAE, pose head on the mean code) but
not their data, input or results. Usage: uv run python demo/train_demo.py OUT_DIR --images 160000 --minutes 95
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import figure
import torch
from torch import nn
from torch.nn import functional as fn

CH = (24, 48, 96, 192, 256)
LATENT = 128
TEST_SEED = 10_000_000  # training seeds stay far below


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = [1, *CH]
        self.enc = nn.Sequential(*[m for i in range(5) for m in (nn.Conv2d(c[i], c[i + 1], 3, 2, 1), nn.BatchNorm2d(c[i + 1]), nn.LeakyReLU(0.2))])  # fmt: skip # noqa: E501
        flat = CH[-1] * 4 * 3
        self.mu, self.lv = nn.Linear(flat, LATENT), nn.Linear(flat, LATENT)
        self.up = nn.Linear(LATENT, flat)
        r = [*CH[::-1]]
        self.dec = nn.Sequential(*[m for i in range(4) for m in (nn.ConvTranspose2d(r[i], r[i + 1], 4, 2, 1), nn.BatchNorm2d(r[i + 1]), nn.LeakyReLU(0.2))], nn.ConvTranspose2d(r[-1], 1, 4, 2, 1))  # fmt: skip # noqa: E501
        self.head = nn.Sequential(nn.Linear(LATENT, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 67))  # fmt: skip # noqa: E501

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.mu(h), self.lv(h).clamp(-12, 6)

    def decode(self, z):
        return torch.sigmoid(self.dec(self.up(z).view(-1, CH[-1], 4, 3)))


def _part(a):
    torch.set_num_threads(1)
    n, seed = a
    im, q, s = figure.make(n, seed)
    return im, torch.cat([q.flatten(1), s], 1)


def dataset(n: int, base: int, workers: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    jobs = [(500, base + i) for i in range(n // 500)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        parts = list(ex.map(_part, jobs))
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def outline(im: torch.Tensor, rough: bool) -> torch.Tensor:
    """Flat outline of the figure; ``rough`` makes its edge as untidy as a photo cut-out."""
    m = (im > 0).float()[:, None]
    if not rough:
        return m
    n = len(m)
    amp = torch.rand(n, 1, 1, 1) * 0.42
    noise = fn.interpolate(
        torch.randn(n, 1, 16, 12), size=m.shape[-2:], mode="bilinear", align_corners=False
    )
    bias = (torch.rand(n, 1, 1, 1) - 0.6) * 0.3
    soft = fn.avg_pool2d(m, 5, 1, 2)
    return ((soft + amp * noise * (soft > 0.02) + bias * 0.3) > 0.5).float()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--images", type=int, default=160_000)
    a.add_argument("--minutes", type=float, default=95)
    a.add_argument("--beta", type=float, default=0.1)
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    t0 = time.time()
    im, y = dataset(a.images, 0)
    tim, ty = dataset(4000, TEST_SEED)
    print(f"data {len(im)} in {time.time() - t0:.0f}s", flush=True)
    mean, sd = y.mean(0), y.std(0).clamp_min(1e-4)
    net, bs = Net(), 96
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scale = figure.H * figure.W

    def test() -> dict:
        net.eval()
        with torch.no_grad():
            res = {}
            for rough in (False, True):
                torch.manual_seed(1)
                mse = err = 0.0
                for i in range(0, len(tim), 200):
                    x = outline(tim[i : i + 200], rough)
                    mu, _ = net.encode(x)
                    p = net.head(mu) * sd + mean
                    mse += fn.mse_loss(net.decode(mu)[:, 0], tim[i : i + 200].float() / 255).item()
                    d = (p[:, :63] - ty[i : i + 200, :63]).view(-1, 21, 3)
                    err += d[..., :2].norm(dim=-1).mean().item()
                k = len(tim) // 200
                res["rough" if rough else "clean"] = {"mse": mse / k, "joint_px": err / k}
        net.train()
        return res

    t1, step, last, order, pos = time.time(), 0, 0.0, torch.randperm(len(im)), 0
    while (el := (time.time() - t1) / 60) < a.minutes:
        frac = el / a.minutes
        lr = 1e-3 * min(1, (step + 1) / 300) * 0.5 * (1 + math.cos(math.pi * frac)) + 1e-6
        for gr in opt.param_groups:
            gr["lr"] = lr
        if pos + bs > len(order):
            order, pos = torch.randperm(len(im)), 0
        i = order[pos : pos + bs]
        pos += bs
        t = im[i].float()[:, None] / 255
        x = outline(im[i], True)
        half = bs // 3
        x[:half] = (t[:half] > 0).float()
        mu, lv = net.encode(x)
        rec = net.decode(mu + torch.randn_like(mu) * torch.exp(0.5 * lv))
        kl = 0.5 * (mu**2 + lv.exp() - 1 - lv).sum(1).mean() / scale
        pose = fn.smooth_l1_loss(net.head(mu), (y[i] - mean) / sd)
        loss = fn.mse_loss(rec, t) + 0.1 * (rec - t).abs().mean() + a.beta * kl + 0.03 * pose
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step == 50 or time.time() - last > 300:
            last = time.time()
            r = test()
            print(
                f"{el:.1f} min step {step} loss {loss.item():.4f} kl {kl.item() * scale:.0f} {json.dumps(r)}",
                flush=True,
            )  # noqa: E501
            torch.save(
                {"net": net.state_dict(), "mean": mean, "sd": sd, "step": step, "test": r},
                out / "demo.pt",
            )
    r = test()
    torch.save(
        {"net": net.state_dict(), "mean": mean, "sd": sd, "step": step, "test": r}, out / "demo.pt"
    )
    print("DONE", step, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
