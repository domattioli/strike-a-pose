# ruff: noqa: E501
"""Licence-free posable figure for the browser demo: random people as tapered capsules.

Units: body height = 1, y up, z towards the camera, the person's left at +x. The skeleton and all sizes are
authored here; nothing comes from SMPL. The picture is framed on the outline's bounding box, so a photo cut-out
framed the same way is a comparable input.
"""

import math

import torch

H, W = 128, 96
FIT_H, FIT_W = 114.0, 86.0
JOINTS = (
    "pelvis spine chest neck head "
    "l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand "
    "l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe"
).split()
J = {n: i for i, n in enumerate(JOINTS)}


def _rot(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    x, y, z = (axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)).unbind(-1)
    c, s = torch.cos(ang), torch.sin(ang)
    t = 1 - c
    rows = [
        t * x * x + c, t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c, t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c,
    ]  # fmt: skip
    return torch.stack(rows, -1).reshape(*ang.shape, 3, 3)


def _euler(g: torch.Generator, n: int, sx: float, sy: float, sz: float) -> torch.Tensor:
    e = torch.eye(3)
    out = torch.eye(3).expand(n, 3, 3)
    for ax, s in zip(e, (sx, sy, sz), strict=True):
        a = torch.randn(n, generator=g).clamp(-2, 2) * math.radians(s)
        out = out @ _rot(ax.expand(n, 3), a)
    return out


def _u(g: torch.Generator, n: int, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=g)


def _mv(r: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (r @ v[..., None])[..., 0]


def sample_people(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Joints ``[n, 21, 3]`` and shape ``[n, 4]`` (limb, torso, head thickness, hip width)."""
    limb, torso = _u(g, n, 0.72, 1.5), _u(g, n, 0.75, 1.55)
    torso = 0.5 * torso + 0.5 * limb.clamp(0.75, 1.55)
    head, hipw = _u(g, n, 0.88, 1.25), _u(g, n, 0.85, 1.3)
    leg, arm, shw = _u(g, n, 0.9, 1.08), _u(g, n, 0.9, 1.1), _u(g, n, 0.85, 1.2)
    zero = torch.zeros(n)

    def v(x, y, z=0.0):
        return torch.stack([torch.as_tensor(q).expand(n) if not torch.is_tensor(q) else q for q in (x, y, z)], -1).float()  # fmt: skip # noqa: E501

    yaw = (torch.randn(n, generator=g) * 24).clamp(-60, 60)
    root = _rot(v(0.0, 1.0), torch.deg2rad(yaw)) @ _euler(g, n, 7, 0, 7)
    s1 = root @ _euler(g, n, 8, 6, 7)
    s2 = s1 @ _euler(g, n, 8, 6, 7)
    nk = s2 @ _euler(g, n, 12, 14, 10)
    p = torch.zeros(n, 21, 3)
    p[:, 1] = _mv(root, v(0.0, 0.10))
    p[:, 2] = p[:, 1] + _mv(s1, v(0.0, 0.11))
    p[:, 3] = p[:, 2] + _mv(s2, v(0.0, 0.085))
    p[:, 4] = p[:, 3] + _mv(nk, v(0.0, 0.082, 0.012))
    kind = torch.rand(n, 2, generator=g)
    for k, side in enumerate((1.0, -1.0)):
        a0 = 5 + 4 * k
        # arm: abduction from straight down, then swing forward; three habits
        r = kind[:, 0] if k == 0 else (kind[:, 0] + 0.35 * (torch.rand(n, generator=g) < 0.4)) % 1
        down, wide = r < 0.38, r > 0.8
        ab = torch.where(
            down, _u(g, n, 3, 38), torch.where(wide, _u(g, n, -15, 178), _u(g, n, 15, 165))
        )
        fw = torch.where(
            down, _u(g, n, -22, 35), torch.where(wide, _u(g, n, -50, 110), _u(g, n, -20, 55))
        )
        fl = torch.where(
            down, _u(g, n, 0, 70), torch.where(wide, _u(g, n, 0, 145), _u(g, n, 0, 140))
        )
        fl = torch.where(torch.rand(n, generator=g) < 0.3, fl * 0.12, fl)
        a, f = torch.deg2rad(ab), torch.deg2rad(fw)
        up = v(side * torch.sin(a), -torch.cos(a) * torch.cos(f), torch.cos(a).abs() * torch.sin(f) + 0.3 * torch.sin(a) * torch.sin(f))  # fmt: skip # noqa: E501
        up = up / up.norm(dim=-1, keepdim=True)
        # the elbow folds towards a random mix of inwards, forwards and up/down
        want = v(-side * _u(g, n, -0.3, 1.0), _u(g, n, -0.8, 1.0), _u(g, n, 0.0, 1.0))
        want = want - (want * up).sum(-1, keepdim=True) * up
        want = want / want.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        fr = torch.deg2rad(fl)[:, None]
        fo = torch.cos(fr) * up + torch.sin(fr) * want
        p[:, a0] = p[:, 2] + _mv(s2, v(side * 0.098 * shw, 0.055))
        p[:, a0 + 1] = p[:, a0] + _mv(s2, up) * (0.168 * arm)[:, None]
        p[:, a0 + 2] = p[:, a0 + 1] + _mv(s2, fo) * (0.145 * arm)[:, None]
        p[:, a0 + 3] = p[:, a0 + 2] + _mv(s2, fo) * (0.07 * arm)[:, None]
        l0 = 13 + 4 * k
        r = kind[:, 1] if k == 0 else (kind[:, 1] + 0.5 * (torch.rand(n, generator=g) < 0.4)) % 1
        calm = r < 0.65
        ab = torch.where(calm, _u(g, n, -2, 24), _u(g, n, -12, 75))
        fw = torch.where(calm, _u(g, n, -12, 18), _u(g, n, -35, 100))
        kn = torch.where(calm, _u(g, n, 0, 22), _u(g, n, 0, 125))
        a, f, kf = torch.deg2rad(ab), torch.deg2rad(fw), torch.deg2rad(kn)
        th = v(side * torch.sin(a), -torch.cos(a) * torch.cos(f), torch.cos(a) * torch.sin(f))
        th = th / th.norm(dim=-1, keepdim=True)
        back = v(-side * 0.25 * torch.sin(a), -torch.sin(f) * 0.6, -torch.cos(f).abs() - 0.1)
        back = back - (back * th).sum(-1, keepdim=True) * th
        back = back / back.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sh = torch.cos(kf)[:, None] * th + torch.sin(kf)[:, None] * back
        ft = v(side * _u(g, n, 0.0, 0.9), zero - 0.25, _u(g, n, 0.4, 1.0))
        ft = ft / ft.norm(dim=-1, keepdim=True)
        p[:, l0] = _mv(root, v(side * 0.05 * hipw, -0.012))
        p[:, l0 + 1] = p[:, l0] + _mv(root, th) * (0.245 * leg)[:, None]
        p[:, l0 + 2] = p[:, l0 + 1] + _mv(root, sh) * (0.24 * leg)[:, None]
        p[:, l0 + 3] = p[:, l0 + 2] + _mv(root, ft) * 0.085
    return p, torch.stack([limb, torso, head, hipw], -1)


# (joint a, joint b, radius a, radius b, which thickness: 0 limb, 1 torso, 2 head)
PARTS = [
    ("pelvis", "spine", 0.074, 0.066, 1), ("spine", "chest", 0.066, 0.076, 1),
    ("chest", "neck", 0.06, 0.036, 1), ("neck", "head", 0.03, 0.032, 2), ("head", "head", 0.054, 0.054, 2),
    ("l_shoulder", "r_shoulder", 0.038, 0.038, 1), ("l_hip", "r_hip", 0.062, 0.062, 1),
    ("l_shoulder", "l_hip", 0.040, 0.046, 1), ("r_shoulder", "r_hip", 0.040, 0.046, 1),
    ("l_shoulder", "l_elbow", 0.034, 0.026, 0), ("l_elbow", "l_wrist", 0.027, 0.018, 0),
    ("l_wrist", "l_hand", 0.019, 0.015, 0),
    ("r_shoulder", "r_elbow", 0.034, 0.026, 0), ("r_elbow", "r_wrist", 0.027, 0.018, 0),
    ("r_wrist", "r_hand", 0.019, 0.015, 0),
    ("l_hip", "l_knee", 0.056, 0.038, 0), ("l_knee", "l_ankle", 0.039, 0.024, 0),
    ("l_ankle", "l_toe", 0.026, 0.02, 0),
    ("r_hip", "r_knee", 0.056, 0.038, 0), ("r_knee", "r_ankle", 0.039, 0.024, 0),
    ("r_ankle", "r_toe", 0.026, 0.02, 0),
]  # fmt: skip
_A = torch.tensor([J[a] for a, *_ in PARTS])
_B = torch.tensor([J[b] for _, b, *_ in PARTS])
_RA = torch.tensor([p[2] for p in PARTS])
_RB = torch.tensor([p[3] for p in PARTS])
_K = torch.tensor([p[4] for p in PARTS])


def frame(p: torch.Tensor, shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit each person's outline into the picture: joints in pixels ``[n, 21, 3]`` and radii."""
    th = shape[:, _K]
    ra, rb = _RA * th, _RB * th
    a, b = p[:, _A], p[:, _B]
    lo = torch.minimum(a[..., :2] - ra[..., None], b[..., :2] - rb[..., None]).amin(1)
    hi = torch.maximum(a[..., :2] + ra[..., None], b[..., :2] + rb[..., None]).amax(1)
    size = hi - lo
    s = torch.minimum(FIT_W / size[:, 0], FIT_H / size[:, 1])
    mid = (lo + hi) / 2
    q = p.clone()
    q[..., 0] = W / 2 + (p[..., 0] - mid[:, None, 0]) * s[:, None]
    q[..., 1] = H / 2 - (p[..., 1] - mid[:, None, 1]) * s[:, None]
    q[..., 2] = p[..., 2] * s[:, None]
    return q, ra * s[:, None], rb * s[:, None]


_Y, _X = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")


def draw(q: torch.Tensor, ra: torch.Tensor, rb: torch.Tensor) -> torch.Tensor:
    """Shaded bodies ``[n, H, W]`` in 0..1; the background is exactly 0 and the body is at least 0.2."""
    n = len(q)
    depth = torch.full((n, H, W), -1e9)
    out = torch.zeros(n, H, W)
    for k in range(len(PARTS)):
        a, b = q[:, _A[k]], q[:, _B[k]]
        d = b - a
        dx, dy = _X - a[:, 0, None, None], _Y - a[:, 1, None, None]
        ll = (d[:, 0] ** 2 + d[:, 1] ** 2).clamp_min(1e-6)[:, None, None]
        t = ((dx * d[:, 0, None, None] + dy * d[:, 1, None, None]) / ll).clamp(0, 1)
        r = ra[:, k, None, None] + t * (rb[:, k] - ra[:, k])[:, None, None]
        d2 = (dx - t * d[:, 0, None, None]) ** 2 + (dy - t * d[:, 1, None, None]) ** 2
        h = torch.sqrt((r * r - d2).clamp_min(0))
        z = a[:, 2, None, None] + t * d[:, 2, None, None] + h
        near = (d2 < r * r) & (z > depth)
        depth = torch.where(near, z, depth)
        out = torch.where(near, 0.2 + 0.7 * (h / r) ** 0.8, out)
    return out


def make(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Images as uint8, joints in pixels and shape."""
    g = torch.Generator().manual_seed(seed)
    p, shape = sample_people(n, g)
    q, ra, rb = frame(p, shape)
    return (draw(q, ra, rb) * 255).round().to(torch.uint8), q, shape
