"""Pose head on the sampled z (spec 022 FR-001..FR-004)."""

import csv
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from strike_a_pose.data import PoseImageDataset, make_split, write_split
from strike_a_pose.datagen.io import load_manifest
from strike_a_pose.eval.config import ConfigError
from strike_a_pose.eval.metrics import gradient_loss
from strike_a_pose.models import ConvAutoencoder, PoseHead, load_checkpoint
from strike_a_pose.train import trainer
from strike_a_pose.train.cli import main
from strike_a_pose.train.config import (
    LEGACY_VALUES,
    TrainConfig,
    config_from_dict,
    load_config,
)
from strike_a_pose.train.objective import (
    Objective,
    gaussian_kl,
    recon_loss,
    reparameterize,
    shift_batch,
)
from strike_a_pose.train.trainer import (
    CL,
    PoseBatch,
    load_split,
    make_optimizer,
    pose_loss,
    run_training,
    to_float,
    train_epoch,
)

ROOT = Path(__file__).parents[1]
CFG = ROOT / "configs" / "ae_fixture.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "smpl_fixture"
SPLIT = ROOT / "splits" / "smpl_fixture.json"
SMALL = {"channels": [4, 4, 4, 4, 4, 4], "latent_dim": 8}
VAE = {"variational": True, "beta": 0.1}
BASE = {"dataset_dir": "d", "split_file": "s"}
HEADZ = {**VAE, "pose_weight": 0.03, "pose_input": "z"}


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


@pytest.fixture(scope="module")
def train_images() -> torch.Tensor:
    ds = PoseImageDataset(FIXTURE, split="train", split_file=SPLIT)
    return load_split(ds, batch_size=4)["image"]


def _cfg(tmp_path: Path, root: str, **kw) -> TrainConfig:
    """Fixture images with a val pose (train 1 / val 1 / test 0: the committed fixture split
    has an empty val, hence no best.pt); only val is scored."""
    sp = tmp_path / "val_split.json"
    if not sp.exists():
        write_split(make_split(load_manifest(FIXTURE), 0, (0.5, 0.5, 0.0)), sp)
    return load_config(CFG).with_overrides(
        run_root=str(tmp_path / root), split_file=str(sp), epochs=3,
        eval_splits=["val"], figure_split="val", **SMALL, **kw,
    )  # fmt: skip


@pytest.fixture
def varied(monkeypatch):
    """The fixture's train split is one pose, so no joint varies (no pose target); add a fixed
    per-image offset (seeded per call, so repeats and resumes see the same labels)."""
    real = trainer.load_split

    def noisy(*args, **kw):
        a = real(*args, **kw)
        if "joints_world" in a:
            g = torch.Generator().manual_seed(7)
            a["joints_world"] += 0.05 * torch.randn(a["joints_world"].shape, generator=g)
        return a

    monkeypatch.setattr(trainer, "load_split", noisy)


def _rows(d: Path) -> list[dict]:
    with (d / "history.csv").open() as fh:
        return [{k: v for k, v in r.items() if k != "epoch_s"} for r in csv.DictReader(fh)]


def _metrics(d: Path) -> dict:
    return json.loads((d / "metrics.json").read_text())


# frozen pre-022 loop (spec 022 FR-003); never edit
def _train_epoch_pre_022(
    model: ConvAutoencoder,
    opt: torch.optim.Optimizer,
    images: torch.Tensor,
    batch_size: int,
    gen: torch.Generator,
    sched: torch.optim.lr_scheduler.LRScheduler | None = None,
    objective: Objective | None = None,
    pose: PoseBatch | None = None,
) -> dict:
    """One shuffled pass (last batch may be smaller) under ``objective`` (spec 011; None:
    the plain AE, today's computation). Loss (spec 021 FR-002), each term only when on, in
    this order: ``recon + gradient_weight``·grad (spec 020) ``+ beta``·KL/(H·W) (spec 011,
    variational) ``+ pose_weight``·pose (spec 018; the head reads mu, never z). Returns the
    epoch means of the loss (``train_loss``), of its reconstruction term (``train_recon``),
    of the KL term (``train_kl``, None unless variational), of the pose term (``train_pose``,
    None unless ``pose`` is given), of the gradient term (``train_grad``, None unless
    ``gradient_weight`` > 0) and the last lr used (``lr``)."""
    obj = objective or Objective()
    model.train()
    if pose is not None:
        pose.head.train()
    n = images.shape[0]
    perm = torch.randperm(n, generator=gen)
    total = recon_total = 0.0
    kl_total: float | None = None
    pose_total: float | None = None if pose is None else 0.0
    grad_total: float | None = None if not obj.gradient_weight else 0.0
    lr = float("nan")
    for i in range(0, n, batch_size):
        idx = perm[i : i + batch_size]
        x = to_float(shift_batch(images[idx], obj.shift_px)).contiguous(memory_format=CL)
        opt.zero_grad(set_to_none=True)
        mu, logvar = model.encode_dist(x)  # (encoder(x), None) for the plain AE
        z = mu if logvar is None else reparameterize(mu, logvar)
        if obj.dropout:  # bottleneck dropout, training only (p = 0: no call, no draw)
            z = F.dropout(z, obj.dropout, training=True)
        y = model.decode(z)
        recon = recon_loss(y, x, obj.mask_weight)
        loss = recon
        if obj.gradient_weight:  # spec 020: + gamma * gradient term
            g = gradient_loss(y, x)
            loss = loss + obj.gradient_weight * g
            grad_total += float(g.detach()) * len(idx)
        if logvar is not None:  # spec 011: KL in per-pixel units, (SSE + beta·KL) / (H·W)
            kl = gaussian_kl(mu, logvar)
            loss = loss + obj.beta * kl / (x.shape[2] * x.shape[3])
            kl_total = (kl_total or 0.0) + float(kl.detach()) * len(idx)
        if pose is not None:  # spec 018 / 021 FR-002: the head reads mu (deterministic), never z
            pl = pose_loss(pose.head(mu), pose.targets[idx], pose.active)
            loss = loss + obj.pose_weight * pl
            pose_total += float(pl.detach()) * len(idx)
        loss.backward()
        lr = float(opt.param_groups[0]["lr"])
        opt.step()
        if sched is not None:
            sched.step()
        total += float(loss.detach()) * len(idx)
        recon_total += float(recon.detach()) * len(idx)
    kl_mean = None if kl_total is None else kl_total / n
    pose_mean = None if pose_total is None else pose_total / n
    grad_mean = None if grad_total is None else grad_total / n
    return {
        "train_loss": total / n,
        "train_recon": recon_total / n,
        "train_kl": kl_mean,
        "train_pose": pose_mean,
        "train_grad": grad_mean,
        "lr": lr,
    }


def _setup(variational, with_pose, image_size):
    torch.manual_seed(0)
    m = ConvAutoencoder(image_size, 8, [4] * 6, variational).to(memory_format=CL)
    pose = None
    params = list(m.parameters())
    if with_pose:
        head = PoseHead(8)
        n_targets = 72
        pose = (head, n_targets)
        params += list(head.parameters())
    opt = make_optimizer(params, TrainConfig("d", "s.json"))
    return m, pose, opt


@pytest.mark.parametrize(
    ("variational", "objective_kw", "with_pose"),
    [
        (False, {}, False),
        (True, {"beta": 0.1}, False),
        (False, {"pose_weight": 0.03}, True),
        (False, {"gradient_weight": 0.5, "pose_weight": 0.03}, True),
        (False, {"mask_weight": 4.0}, False),
        (True, {"beta": 0.1, "pose_weight": 0.03}, True),
        (True, {"beta": 0.1, "gradient_weight": 0.5}, False),
        (True, {"beta": 0.1, "gradient_weight": 0.5, "pose_weight": 0.03}, True),
        (True, {"beta": 0.1, "pose_weight": 0.03, "pose_input": "mu"}, True),
    ],
)
def test_train_epoch_matches_pre_022(train_images, variational, objective_kw, with_pose):
    n = train_images.shape[0]
    image_size = tuple(train_images.shape[-2:])
    targets = torch.randn(n, 72, generator=torch.Generator().manual_seed(3))
    active = torch.ones(72, dtype=torch.bool)
    runs = []
    for fn in (train_epoch, _train_epoch_pre_022):
        m, hp, opt = _setup(variational, with_pose, image_size)
        pose = None if hp is None else PoseBatch(hp[0], targets, active)
        gen = torch.Generator().manual_seed(1)
        stats = []
        for _ in range(2):
            torch.manual_seed(5)
            stats.append(
                fn(m, opt, train_images, 3, gen, objective=Objective(**objective_kw), pose=pose)
            )
        runs.append((stats, m, hp))
    (sa, a, ha), (sb, b, hb) = runs
    assert sa == sb
    assert all(
        torch.equal(p, q)
        for p, q in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    )
    if with_pose:
        assert all(
            torch.equal(p, q)
            for p, q in zip(ha[0].state_dict().values(), hb[0].state_dict().values(), strict=True)
        )


def test_pose_input_default_and_legacy():
    assert TrainConfig("d", "s").pose_input == "mu"
    assert LEGACY_VALUES["pose_input"] == "mu"
    assert Objective().pose_input == "mu"
    assert Objective.from_config(load_config(CFG).with_overrides(**HEADZ)).pose_input == "z"
    assert config_from_dict({**BASE, **HEADZ}).pose_input == "z"


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"pose_input": "z"}, "pose_input: 'z' needs variational"),
        ({**VAE, "pose_input": "z"}, "pose_input: 'z' needs pose_weight"),
        (
            {**VAE, "pose_weight": 0.03, "pose_input": "sigma"},
            r"pose_input: one of \['mu', 'z'\]",
        ),
        ({"pose_input": 1}, "pose_input: must be a non-empty string"),
        ({"pose_input": ""}, "pose_input: must be a non-empty string"),
    ],
)
def test_pose_input_invalid(kw, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict({**BASE, **kw})


def test_head_on_z_reads_decoder_z(train_images, monkeypatch):
    seen_in: list[torch.Tensor] = []
    mus: list[torch.Tensor] = []
    zs: list[torch.Tensor] = []
    dec_in: list[torch.Tensor] = []

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = PoseHead(8)

        def forward(self, x):
            seen_in.append(x.detach().clone())
            return self.inner(x)

    def fake_reparameterize(mu, logvar):
        mus.append(mu.detach().clone())
        out = mu + 100.0
        zs.append(out.detach().clone())
        return out

    monkeypatch.setattr(trainer, "reparameterize", fake_reparameterize)
    n = train_images.shape[0]
    image_size = tuple(train_images.shape[-2:])
    torch.manual_seed(0)
    m = ConvAutoencoder(image_size, 8, [4] * 6, True).to(memory_format=CL)
    orig = m.decode
    m.decode = lambda z: (dec_in.append(z.detach().clone()), orig(z))[1]
    spy = Spy()
    pose = PoseBatch(spy, torch.randn(n, 72), torch.ones(72, dtype=torch.bool))
    opt = make_optimizer([*m.parameters(), *spy.parameters()], TrainConfig("d", "s.json"))
    st = train_epoch(
        m, opt, train_images, n, torch.Generator().manual_seed(0),
        objective=Objective(beta=0.1, pose_weight=0.03, pose_input="z"), pose=pose,
    )  # fmt: skip
    assert st["train_pose"] is not None and st["train_kl"] is not None
    assert len(seen_in) == len(zs) == len(dec_in) == 1
    assert torch.equal(seen_in[0], zs[0])
    assert torch.equal(dec_in[0], zs[0])
    assert not torch.equal(seen_in[0], mus[0])


def test_head_on_z_gradient_reaches_logvar(train_images):
    n = train_images.shape[0]
    image_size = tuple(train_images.shape[-2:])
    targets = torch.randn(n, 72, generator=torch.Generator().manual_seed(3))
    active = torch.ones(72, dtype=torch.bool)
    g = {}
    for pi in ("mu", "z"):
        m, hp, _ = _setup(True, True, image_size)
        opt = torch.optim.SGD([*m.parameters(), *hp[0].parameters()], lr=0.0)
        torch.manual_seed(5)
        train_epoch(
            m, opt, train_images, n, torch.Generator().manual_seed(1),
            objective=Objective(beta=0.1, pose_weight=0.03, pose_input=pi),
            pose=PoseBatch(hp[0], targets, active),
        )  # fmt: skip
        g[pi] = {k: p.grad.clone() for k, p in m.named_parameters()}
    for k in g["mu"]:
        if k.startswith("decoder."):
            assert torch.equal(g["mu"][k], g["z"][k]), k
    assert not torch.equal(g["mu"]["logvar.weight"], g["z"]["logvar.weight"])


def _image_hw() -> int:
    ds = PoseImageDataset(FIXTURE, split="train", split_file=SPLIT)
    h, w = ds.image_size
    return h * w


def test_head_on_z_run_records(tmp_path, varied):
    d = run_training(_cfg(tmp_path, "a", **HEADZ))
    hw = _image_hw()
    for r in _rows(d):
        kl, pose = float(r["train_kl"]), float(r["train_pose"])
        assert math.isfinite(kl) and kl > 0 and math.isfinite(pose) and pose > 0
        assert r["train_grad"] == ""
        want = float(r["train_recon"]) + 0.1 * kl / hw + 0.03 * pose
        assert float(r["train_loss"]) == pytest.approx(want, rel=1e-6)
    m = _metrics(d)
    assert m["training"]["objective"]["pose_input"] == "z"
    assert m["pose_head"]["pose_input"] == "z"
    assert m["pose_head"]["pose_weight"] == 0.03
    assert math.isfinite(m["splits"]["val"]["pose_head"]["mpjpe_mm"])
    assert yaml.safe_load((d / "config.yaml").read_text())["pose_input"] == "z"
    assert "pose_head" in torch.load(d / "best.pt")
    assert load_checkpoint(d / "best.pt")[0].variational is True


def test_head_on_mu_records_and_differs(tmp_path, varied):
    a = run_training(_cfg(tmp_path, "mu", **VAE, pose_weight=0.03))
    b = run_training(_cfg(tmp_path, "z", **HEADZ))
    assert _metrics(a)["training"]["objective"]["pose_input"] == "mu"
    assert _metrics(a)["pose_head"]["pose_input"] == "mu"
    assert [r["train_pose"] for r in _rows(a)] != [r["train_pose"] for r in _rows(b)]


def test_head_on_z_run_repeats(tmp_path, varied):
    a = run_training(_cfg(tmp_path, "a", **HEADZ))
    b = run_training(_cfg(tmp_path, "b", **HEADZ))
    assert _rows(a) == _rows(b)
    assert _metrics(a)["splits"]["val"]["pose_head"] == _metrics(b)["splits"]["val"]["pose_head"]


def test_head_on_z_resume_equals_uninterrupted(tmp_path, varied):
    full = run_training(_cfg(tmp_path, "full", **HEADZ))
    d = run_training(_cfg(tmp_path, "cut", **HEADZ), stop_after_epoch=1)
    assert main(["--resume", str(d)]) == 0
    assert _rows(d) == _rows(full)
    ha, hb = torch.load(d / "best.pt")["pose_head"], torch.load(full / "best.pt")["pose_head"]
    assert all(torch.equal(ha[k], hb[k]) for k in hb)
    assert _metrics(d)["splits"]["val"]["pose_head"] == _metrics(full)["splits"]["val"]["pose_head"]


def test_pre_022_run_dir_resumes(tmp_path):
    full = run_training(_cfg(tmp_path, "full"))
    d = run_training(_cfg(tmp_path, "cut"), stop_after_epoch=1)
    c = yaml.safe_load((d / "config.yaml").read_text())
    del c["pose_input"]
    (d / "config.yaml").write_text(yaml.safe_dump(c))
    ck = torch.load(d / "checkpoint.pt")
    del ck["config"]["pose_input"]
    torch.save(ck, d / "checkpoint.pt")
    assert main(["--resume", str(d)]) == 0
    assert _rows(d) == _rows(full)
