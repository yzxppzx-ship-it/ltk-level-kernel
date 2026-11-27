"""Model zoo for the pool experiments: small CIFAR ResNets + a small ViT.

Every model exposes `embed(x)` -> penultimate representation, which is what the
spectral metrics (d_eff) are computed on.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        if stride == 1 and cin == cout:
            self.short = nn.Identity()
        else:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.short(x))


class SmallResNet(nn.Module):
    """CIFAR-style ResNet. blocks=(1,1,1) ~ ResNet-14, (2,2,2) ~ ResNet-20."""

    def __init__(self, in_ch: int, n_classes: int, width: int = 64, blocks=(1, 1, 1)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        layers, cin = [], width
        for i, nb in enumerate(blocks):
            cout = width * (2 ** i)
            for j in range(nb):
                stride = 2 if (j == 0 and i > 0) else 1
                layers.append(BasicBlock(cin, cout, stride))
                cin = cout
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, n_classes)
        self.embed_dim = cin

    def embed(self, x):
        return self.pool(self.body(self.stem(x))).flatten(1)

    def forward(self, x):
        return self.fc(self.embed(x))


class PatchEmbed(nn.Module):
    def __init__(self, in_ch, dim, patch):
        super().__init__()
        self.p = nn.Conv2d(in_ch, dim, patch, patch)

    def forward(self, x):
        return self.p(x).flatten(2).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.att = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class SmallViT(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, img: int = 32, patch: int = 4,
                 dim: int = 128, depth: int = 3, heads: int = 4):
        super().__init__()
        self.patch = PatchEmbed(in_ch, dim, patch)
        n_tok = (img // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, n_classes)
        self.embed_dim = dim

    def embed(self, x):
        h = self.patch(x)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1) + self.pos
        for b in self.blocks:
            h = b(h)
        return self.norm(h)[:, 0]

    def forward(self, x):
        return self.fc(self.embed(x))


class RankMasked(nn.Module):
    """Intervention wrapper: restricts the penultimate representation to a
    fixed random r-dimensional subspace, so that d_eff <= r by construction.

    This is our handle for the 2x2 decoupling design (paper/protocol.md §2):
    by scheduling the rank (e.g. r=4 from epoch 0 = "early collapse", r=32 until
    half training then r=4 = "late collapse") we manipulate the d_eff trajectory
    without touching the architecture or the learning rate.

    The mask is h -> h @ (Q_r Q_r^T) with Q a fixed orthogonal basis, so the
    classifier's input dimension is unchanged.
    """

    def __init__(self, base: nn.Module, rank: int, seed: int = 0):
        super().__init__()
        self.base = base
        d = base.embed_dim
        g = torch.Generator().manual_seed(seed)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        self.register_buffer("Q", Q)
        self.d = d
        self.rank = min(rank, d)

    def set_rank(self, rank: int):
        self.rank = max(1, min(int(rank), self.d))

    def _project(self, h):
        Qr = self.Q[:, : self.rank]
        return h @ (Qr @ Qr.t())

    def embed(self, x):
        return self._project(self.base.embed(x))

    def forward(self, x):
        return self.base.fc(self.embed(x))


def build_model(name: str, in_ch: int, n_classes: int, width: float = 1.0,
                depth: str = "r14", img: int = 32, proj_rank: int | None = None,
                proj_seed: int = 0):
    """name in {resnet, vit}. width is a multiplier for the base width.

    proj_rank: if set, wrap the model in RankMasked with that initial rank.
    """
    if name == "resnet":
        blocks = {"r14": (1, 1, 1), "r20": (2, 2, 2), "r8": (1, 1, 0),
                  "r17": (1, 1, 2)}[depth]
        blocks = tuple(b for b in blocks if b > 0)
        model = SmallResNet(in_ch, n_classes, width=int(64 * width), blocks=blocks)
    elif name == "vit":
        model = SmallViT(in_ch, n_classes, img=img, dim=int(128 * width))
    else:
        raise ValueError(name)
    if proj_rank is not None:
        model = RankMasked(model, proj_rank, seed=proj_seed)
    return model
