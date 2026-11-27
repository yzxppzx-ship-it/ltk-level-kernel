"""Model pool definitions.

CRITICAL design constraint (an earlier internal review, DECISIONS R1-05 / competitor G6):

A pool must be *capable of showing rank reversals*. A one-dimensional lr sweep
cannot: better lr -> faster descent -> higher early accuracy -> higher final
accuracy, so the induced ranking is invariant and tau(t) is constant by
construction. Every pool here therefore mixes runs whose EARLY and FINAL
orderings are known to disagree:

  sprinters : weak/no augmentation, high lr, no warmup, narrow
              -> fast early validation accuracy, weaker final accuracy
  marathoners: strong augmentation, moderate lr, longer warmup, wider/deeper
              -> slow early validation accuracy, better final accuracy

The `cross` pool mixes both families plus middle configurations; `mixed` keeps a
few well-separated configurations so that at least some pools are identifiable.

Measured crossover rate per pool is reported as rho_cross(t) by exp/analyze.py.
"""

_ = dict  # shorthand

CROSS = [
    # ---- sprinters: fast start, expected weaker final ----
    dict(lr=3e-3, wd=0.0,   aug=False, width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=2e-3, wd=0.0,   aug=False, width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=1e-3, wd=0.0,   aug=False, width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=3e-3, wd=5e-4,  aug=False, width=1.0, depth="r14", warmup_epochs=0),
    # ---- middle ----
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=False, width=1.0, depth="r14", warmup_epochs=3),
    # ---- marathoners: slow start, expected stronger final ----
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.5, depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.0, depth="r20", warmup_epochs=3),
    dict(lr=5e-4, wd=5e-4,  aug=True,  width=1.5, depth="r14", warmup_epochs=6),
    dict(lr=1e-3, wd=1e-2,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=3e-4, wd=5e-4,  aug=True,  width=1.5, depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3,
         label_smoothing=0.1),
]

# well-separated pool: final accuracies differ a lot (easy ranking control)
SEP = [
    dict(lr=3e-3, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=3e-4, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=1e-2, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=3e-4, wd=1e-2,  aug=False, width=0.5, depth="r14", warmup_epochs=0),
    dict(lr=2e-2, wd=5e-4,  aug=False, width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.0, depth="r20", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.5, depth="r14", warmup_epochs=3),
    dict(lr=1e-1, wd=5e-4,  aug=False, width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=1e-3, wd=5e-4,  aug=False, width=0.5, depth="r14", warmup_epochs=0),
    dict(lr=5e-3, wd=0.0,   aug=True,  width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=1e-4, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=3e-3, wd=1e-1,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
]

MIXED = SEP[:6] + CROSS[:6]

BASE = dict(model="resnet", depth="r14", epochs=40, batch_size=256,
            label_smoothing=0.0, aug=True, warmup_epochs=3, width=1.0,
            lr=1e-3, wd=5e-4)


def _c(**kw):
    d = dict(BASE)
    d.update(kw)
    return d




# A pool that is *identifiable by construction*: wide final-accuracy spread, no
# divergent learning rates. Used to validate the identifiability gate itself (the gate
# should pass here) and to check whether the free-baseline conclusion survives when the
# pool is easy.
SEP2 = [
    dict(lr=5e-3, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=3e-3, wd=5e-4,  aug=False, width=1.0, depth="r14", warmup_epochs=0),
    dict(lr=1e-3, wd=1e-1,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=False, width=0.5, depth="r14", warmup_epochs=0),
    dict(lr=3e-4, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
    dict(lr=1e-4, wd=5e-4,  aug=True,  width=1.0, depth="r14", warmup_epochs=3),
]



# ---------------------------------------------------------------------------
# Second architecture family: a small vision transformer.
#
# The an earlier review requirement is that the measurement findings not be an artefact
# of one architecture family. This pool keeps the same six-configuration structure as
# the cross pools (learning rate, weight decay, augmentation, warmup) but replaces the
# residual network with a patch-attention model, so the only thing that changes between
# the ResNet pools and this one is the architecture.
VIT = [
    dict(model="vit", lr=3e-3, wd=0.0,  aug=False, warmup_epochs=0),
    dict(model="vit", lr=1e-3, wd=0.0,  aug=False, warmup_epochs=0),
    dict(model="vit", lr=3e-3, wd=5e-4, aug=False, warmup_epochs=0),
    dict(model="vit", lr=1e-3, wd=5e-4, aug=True,  warmup_epochs=3),
    dict(model="vit", lr=3e-3, wd=5e-4, aug=True,  warmup_epochs=3),
    dict(model="vit", lr=1e-4, wd=5e-4, aug=True,  warmup_epochs=3),
]

POOLS = {
    "cross": [dict(BASE, **c) for c in CROSS],
    "sep": [dict(BASE, **c) for c in SEP],
    "mixed": [dict(BASE, **c) for c in MIXED],
    "sep2": [dict(BASE, **c) for c in SEP2],
    "vit": [dict(BASE, **c) for c in VIT],
}

# an earlier round supplementary pools live in a separate module so the four-pool analysis
# constants stay untouched; they are registered here only so run_pool.py can train them.
from pools_r13 import HETERO8, WIDE8  # noqa: E402
POOLS["hetero8"] = [dict(BASE, **c) for c in HETERO8]
POOLS["wide8"] = [dict(BASE, **c) for c in WIDE8]


def get_pool(name: str):
    if name not in POOLS:
        raise ValueError(f"unknown pool {name}; available {list(POOLS)}")
    return [dict(c) for c in POOLS[name]]
